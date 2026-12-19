"""Evaluate a full MAICC team against the pinned TABX Medium policy."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import torch as th

from src.components.epsilon_schedules import DecayThenFlatSchedule

from .ablation import (
    EVAL_VARIANTS, FIXED_RTG_MODE, RERANK_VARIANTS, RTG_MODE, RTG_VARIANTS,
    get_rerank_mode, reference_variant, rerank_metadata,
)
from .data import BUCKETS, Trajectory, observation_layout, preprocess_obs
from .memory import Query, RerankAudit, decision_batch
from .metrics import Latency, Metrics, append_json
from .tabx_tasks import load_task_params


MAICC_ROOT = Path(__file__).resolve().parents[2]
ENEMY_POLICY = "medium"


def load_unit_types(bank_path, task_ids):
    """Look up original ally slots, including training tasks outside the rollout protocol."""
    def slot_value(value):
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        return value if type(value) is int else None

    with Path(bank_path).open(encoding="utf-8") as stream:
        bank = json.load(stream)
    task_ids = set(map(str, task_ids))
    types = {}
    for task in bank["tasks"]:
        task_id = str(task["task_id"])
        if task_id not in task_ids:
            continue
        scenario = task.get("scenario") or {}
        columns = [scenario.get(key) for key in ("teams", "unit_ids", "attack_types")]
        if not all(isinstance(col, list) for col in columns) or len({len(col) for col in columns}) != 1:
            continue
        # TABX pads allies after the original contiguous team-0 block.
        for slot, values in enumerate(zip(*columns)):
            team, unit, attack = map(slot_value, values)
            if team != 0:
                break
            if unit is not None and attack is not None:
                types[task_id, slot] = dict(unit_id=unit, attack_type=attack)
    return types


def tabx_source(repo, protocol_revision):
    pin = subprocess.check_output(
        ["git", "-C", str(MAICC_ROOT), "ls-tree", "HEAD", "--", "TABX"], text=True).split()
    if len(pin) != 4 or pin[:2] != ["160000", "commit"]:
        raise ValueError("The current MAICC commit does not record a TABX submodule")
    pinned_revision = pin[2]
    repo = Path(repo).resolve()
    top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode or Path(top.stdout.strip()).resolve() != repo:
        raise ValueError(f"TABX checkout missing at {repo}. Run git submodule update --init --recursive -- TABX")
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != pinned_revision:
        raise ValueError(f"MAICC pins TABX at {pinned_revision}, found {revision} in {repo}")
    if protocol_revision != revision:
        raise ValueError(f"Validation protocol requires TABX {protocol_revision}, but MAICC pins {revision}")
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "src/tabx"], text=True)
    if dirty.strip():
        raise ValueError("Validation requires the checked-in TABX source at the pinned revision")
    return repo, revision


class TABXRollout:
    def __init__(self, repo, bank_path, protocol, schema, limit, scaling=None):
        import src

        repo, revision = tabx_source(repo, protocol["tabx_revision"])
        source = str(repo / "src")
        if source not in src.__path__:
            src.__path__.insert(0, source)

        import jax
        import jax.numpy as jnp
        from src.tabx.constants import UnitAction
        from src.tabx.heuristic_policy import LastVisibleTarget, heuristic_policy
        from src.tabx.heuristic_policy import algorithm, utils as heuristic_utils
        from src.tabx import tabx as environment

        self.jax, self.jnp = jax, jnp
        self.idle = UnitAction.IDLE
        self.empty_target = LastVisibleTarget
        modules = {
            "environment_module": Path(environment.__file__).resolve(),
            "heuristic_module": Path(algorithm.__file__).resolve(),
            "heuristic_loader": Path(heuristic_utils.__file__).resolve(),
        }
        if any(not path.is_relative_to(repo / "src" / "tabx") for path in modules.values()):
            raise ValueError(f"TABX imports did not resolve inside {repo}: {modules}")

        selected = {case["task"] for case in protocol["tasks"]}
        self.params, env_config = load_task_params(bank_path, selected, protocol["physics"])
        self.env = environment.TABX(cfg=env_config, max_episode_steps=limit)
        self.allies = tuple(self.env.ally_keys)
        self.enemies = tuple(self.env.enemy_keys)
        first = self.allies[0]
        obs_dim, = self.env.observation_spaces[first].shape
        actual = (len(self.allies), obs_dim, self.env.action_spaces[first].n)
        if actual != (10, 378, 8) or actual != schema:
            raise ValueError(f"TABX evaluation schema {actual} must match (10, 378, 8) and offline records {schema}")
        self.reset_fn = jax.jit(self.env.reset)
        self.step_fn = jax.jit(self.env.step)
        self.avail_fn = jax.jit(self.env.get_avail_actions)
        self.heuristic = jax.jit(heuristic_policy, static_argnums=(3, 4))
        self.stepped = False
        self.enemy_policy = ENEMY_POLICY
        self.enemy_params = heuristic_utils.load_heuristic_params_from_json(self.enemy_policy)
        preset = modules["heuristic_loader"].parent / "parameters" / f"{self.enemy_policy}.json"
        self.provenance = {
            "checkout": str(repo),
            "revision": revision,
            **{name: str(path) for name, path in modules.items()},
            "heuristic_presets": {self.enemy_policy: str(preset)},
        }
        self.scaling = scaling
        if scaling is not None and list(observation_layout(len(self.env.unit_keys), obs_dim)) != scaling["fields"]:
            raise ValueError("TABX evaluation observation fields do not match the train scales")

    def reset(self, task, seed):
        self.key, key = self.jax.random.split(self.jax.random.key(seed))
        self.obs, self.state = self.reset_fn(key, self.params[task])
        self.targets = {unit: self.empty_target() for unit in self.env.unit_keys}

    def is_active(self, unit):
        status = self.state["state"][unit].status
        return bool(status.is_alive.item()) and not bool(status.is_disabled.item())

    def observe(self):
        obs = np.stack([np.asarray(self.obs[unit], dtype=np.float32) for unit in self.allies])
        preprocess_obs(obs, self.scaling)
        avail = self.avail_fn(self.state)
        can_act = np.stack([np.asarray(avail[unit], dtype=bool) for unit in self.allies])
        alive = np.array([self.is_active(unit) for unit in self.allies])
        return obs, can_act, alive

    def actions(self, controlled):
        self.key, key = self.jax.random.split(self.key)
        keys = self.jax.random.split(key, len(self.env.unit_keys))
        selected = {unit: self.jnp.asarray(controlled[unit], dtype=self.jnp.int32) for unit in self.allies}
        for unit, key in zip(self.enemies, keys[len(self.allies):]):
            action = self.idle
            if self.is_active(unit):
                action, self.targets[unit] = self.heuristic(
                    key, self.obs[unit], self.targets[unit], self.env.num_agents, self.env.max_n_zone,
                    self.enemy_params, self.state["physics_params"])
            selected[unit] = self.jnp.asarray(action, dtype=self.jnp.int32).reshape(())
        return self.jax.block_until_ready(selected)

    def step(self, actions):
        self.key, key = self.jax.random.split(self.key)
        self.obs, self.state, rewards, dones, info = self.jax.block_until_ready(
            self.step_fn(key, self.state, actions))
        timeout = bool(np.asarray(info["truncation"]).reshape(-1)[0])
        done = bool(np.asarray(dones["__all__"]))
        win = bool(np.asarray(info["is_win"]).reshape(-1)[0])
        return float(np.asarray(rewards)[0]), done, timeout, win


def load_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if not isinstance(protocol, dict) or set(protocol) != {"tabx_revision", "physics", "tasks"}:
        raise ValueError("Evaluation protocol requires tabx_revision, physics and tasks")
    if any(not isinstance(protocol[key], str) or not protocol[key].strip()
           for key in ("tabx_revision", "physics")):
        raise ValueError("Evaluation requires a pinned TABX revision and physics preset")
    if not isinstance(protocol["tasks"], list) or not protocol["tasks"]:
        raise ValueError("Evaluation requires at least one task with ordered seeds")

    seen = set()
    for case in protocol["tasks"]:
        if not isinstance(case, dict) or set(case) != {"task", "seeds"}:
            raise ValueError(f"Each evaluation task requires a task ID and ordered seeds: {case!r}")
        task, seeds = case["task"], case["seeds"]
        if (type(task) not in (str, int) or not str(task).strip() or str(task) in seen
                or not isinstance(seeds, list) or not seeds
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError(f"Invalid or duplicate evaluation task: {case!r}")
        case["task"] = str(task)
        seen.add(case["task"])
    return protocol


def soft_policy_actions(logits, legal, epsilon, draws):
    masked = logits.masked_fill(~th.as_tensor(legal, device=logits.device), -th.inf)
    if epsilon == 0.0:
        return masked.argmax(-1).cpu().numpy()
    probs = masked.softmax(-1).cpu().numpy()
    cdf = probs.cumsum(axis=1)
    cdf[:, -1] = 1
    sampled = (cdf <= draws[1, :, None]).sum(axis=1)
    # Select the actual legal action if rounding put the inverse CDF on trailing zero mass.
    legal_last = (legal * np.arange(legal.shape[1])).max(axis=1)
    sampled = np.minimum(sampled, legal_last)
    return np.where(draws[0] < epsilon, sampled, masked.argmax(-1).cpu().numpy())


@th.inference_mode()
def rollouts(model, memory, config, env, protocol, device, checkpoint, step, directory, variant="A", *,
             rtg_targets=None, unit_types=None):
    rerank_mode = get_rerank_mode(variant)
    settings = EVAL_VARIANTS[variant]
    audit_enabled = variant in RERANK_VARIANTS
    if audit_enabled and (not settings.offline_memory or settings.online_memory or settings.action_mode != "greedy"
                          or rtg_targets is not None or config["max_return"] != 2.0):
        raise ValueError("Invalid reranking ablation settings")
    dynamic_rtg = variant in RTG_VARIANTS
    if dynamic_rtg != (rtg_targets is not None):
        raise ValueError("RTG targets and evaluation variant are inconsistent")
    if dynamic_rtg:
        for case in protocol["tasks"]:
            if rtg_targets.get(str(case["task"])) is None:
                raise ValueError(f"Missing initial RTG for task {case['task']}")
    variant_metadata = dict(eval_variant=variant, **asdict(settings), **rerank_metadata(variant, config),
                            rtg_mode=RTG_MODE if dynamic_rtg else FIXED_RTG_MODE,
                            rtg_reference_variant=reference_variant(variant))
    model.eval()
    latency, retrieval = Latency(device), Metrics()
    rows = []
    limit = config["episode_limit"]
    schedule = DecayThenFlatSchedule(1, 0.001, 1, decay="exp")
    for case in protocol["tasks"]:
        memory.online.clear()
        task, seeds = case["task"], case["seeds"]
        query_initial_rtg = rtg_targets[str(task)] if dynamic_rtg else None
        effective_rtg = query_initial_rtg if dynamic_rtg else config["max_return"]
        online_limit = len(seeds) if settings.online_memory else 0
        for number, seed in enumerate(seeds, 1):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
            action_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            epsilon = 0.0 if settings.action_mode == "greedy" else float(schedule.eval((number - 1) / len(seeds)))
            online_size = len(memory.online)
            episode_retrieval = Metrics()
            episode_audit = RerankAudit(variant, task, seed, unit_types) if audit_enabled else None
            env.reset(task, seed)
            observations, action_history, rewards, terminal, alive_history = [], [], [], [], []
            for t in range(limit):
                prefix = BUCKETS[t // 128]
                latency.bucket = prefix
                draws = action_rng.random((2, len(env.allies)))
                with latency.measure("environment_observation"):
                    obs, available, alive = env.observe()
                observations.append(obs)
                alive_history.append(alive)
                action_history.append(np.zeros(len(alive), dtype=np.int64))
                rewards.append(0.0)
                terminal.append(False)
                ep = Trajectory(np.asarray(observations), np.asarray(action_history), np.asarray(rewards, dtype=np.float32),
                                np.asarray(terminal), np.asarray(alive_history))
                controlled = {unit: env.idle for unit in env.allies}
                agents = np.flatnonzero(alive)
                if agents.size:
                    queries = [Query(ep, int(i), t) for i in agents]
                    if settings.offline_memory:
                        with latency.measure("dem_encode", cuda=True):
                            keys, _ = memory.encode_episodes(model, [ep], online_query=True)
                        contexts = memory.retrieve(
                            queries, keys[0, t, agents], episode_retrieval, online_limit=online_limit,
                            rng=rng, latency=latency, rerank_mode=rerank_mode, rerank_audit=episode_audit)
                        retrieval.add(prefix + "/dem_input_tokens", len(alive) * (t + 1) * 3)
                        retrieval.add(prefix + "/dem_valid_tokens", ep.alive.sum() * 3)
                    else:
                        contexts = [[] for _ in queries]
                    with latency.measure("dt_inference", cuda=True):
                        inputs, tokens, valid = decision_batch(
                            queries, contexts, config, device, evaluation=True,
                            no_context=not settings.offline_memory, query_initial_rtg=query_initial_rtg)
                        logits = model("dt", *inputs)
                        actions = soft_policy_actions(logits, available[agents], epsilon, draws[:, agents])
                    retrieval.add(prefix + "/dt_input_tokens", tokens * len(agents))
                    retrieval.add(prefix + "/dt_valid_tokens", valid.sum())
                    controlled.update((env.allies[i], action) for i, action in zip(agents, actions))
                with latency.measure("enemy_actions"):
                    actions = env.actions(controlled)
                with latency.measure("environment_step" if env.stepped else "environment_step_cold"):
                    reward, done, timeout, win = env.step(actions)
                env.stepped = True
                rewards[-1] = reward
                terminal[-1] = done and not timeout
                action_history[-1] = np.array([int(actions[unit]) for unit in env.allies])
                if done:
                    break
            else:
                raise RuntimeError(f"TABX did not end task {task} (seed {seed}) within {limit} steps")
            latency.bucket = None
            retrieval.merge(episode_retrieval)
            hits = [episode_retrieval.values[f"{bucket}/online_hit_ratio"] for bucket in BUCKETS]
            online_hits, retrieved = map(sum, zip(*hits))
            online_inserted = settings.online_memory and number < len(seeds)
            if online_inserted:
                with latency.measure("online_index_dem_encode", cuda=True):
                    ep = Trajectory(np.asarray(observations), np.asarray(action_history), np.asarray(rewards, dtype=np.float32),
                                    np.asarray(terminal), np.asarray(alive_history))
                    memory.insert(model, ep)
            row = dict(**variant_metadata, checkpoint=str(checkpoint), optimizer_step=step, task=task, seed=seed,
                       enemy_policy=env.enemy_policy, task_episode=number, initial_rtg=float(effective_rtg),
                       online_memory_size=online_size, online_inserted=online_inserted,
                       online_hits=int(online_hits), offline_hits=int(retrieved - online_hits),
                       retrieved_count=int(retrieved),
                       sampling_probability=epsilon, online_hit_ratio=online_hits / retrieved if retrieved else None,
                       action_trace_sha256=sha256(np.asarray(action_history, dtype="<i8").tobytes()).hexdigest(),
                       win=win, episode_length=len(rewards), timeout=timeout, index_version=memory.version,
                       **{"return": sum(rewards)})
            if episode_audit is not None:
                stats = episode_audit.summary()
                if stats["retrieved_count"] != row["retrieved_count"]:
                    raise ValueError("Audit and retrieval hit counts differ")
                row.update(stats)
                with (directory / "retrieval_audit.jsonl").open("a", encoding="utf-8") as stream:
                    for record in episode_audit.rows:
                        stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            append_json(directory / "episodes.jsonl", row)
            rows.append(row)
    memory.online.clear()
    timings = latency.summary()
    for module in ("dem_encode", "faiss_retrieval", "dt_inference"):
        timings.setdefault(f"385-512/{module}", {"count": 0})
    return summarize(rows), timings, retrieval


def summarize(rows):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)

    def score(episodes):
        wins = sum(episode["win"] for episode in episodes)
        return {"wins": wins, "episodes": len(episodes), "win_rate": wins / len(episodes)}

    return {**score(rows), "by_task": {task: score(episodes) for task, episodes in by_task.items()}}
