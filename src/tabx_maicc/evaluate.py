"""Fixed validation with teacher-forced actions and live TABX rollouts."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import torch as th
from torch.nn import functional as F

from src.components.epsilon_schedules import DecayThenFlatSchedule

from .data import BUCKETS, Trajectory, observation_layout, preprocess_obs
from .memory import Query, decision_batch
from .metrics import Latency, Metrics, append_json
from .tabx_tasks import load_task_params


def validate_actions(model, records, memory, config, device):
    result = Metrics()
    model.eval()
    with th.inference_mode():
        for i, row in enumerate(records.episodes):
            ep = records.load(i)
            keys, _ = memory.encode_episodes(model, [ep])
            for t in range(row.length):
                agents = np.flatnonzero(ep.alive[t])
                if not len(agents):
                    continue
                queries = [Query(ep, int(agent), t) for agent in agents]
                contexts = memory.retrieve(queries, keys[0, t, agents], result)
                target = th.as_tensor(ep.labels[t, agents], device=device)
                prefix = BUCKETS[t // 128]
                for ablated in (False, True):
                    args, _, _ = decision_batch(queries, contexts, config, device, no_context=ablated)
                    logits = model("dt", *args)
                    scope = f"{prefix}/{'no_context' if ablated else 'with_context'}"
                    result.add(scope + "/action_nll", F.cross_entropy(logits, target, reduction="sum"), len(agents))
                    result.add(scope + "/action_accuracy", (logits.argmax(-1) == target).sum(), len(agents))
                result.add(prefix + "/actions", len(agents))
    return result


MAICC_ROOT = Path(__file__).resolve().parents[2]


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

        selected = {case["task"] for case in protocol["lineups"]}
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
        self.enemy_policy = protocol["enemy_policy"]
        policy_names = {self.enemy_policy}
        policy_names.update(case["policy_tier"] for case in protocol["lineups"] if case["policy_tier"])
        if any(case["focal_policy"] == "expert" for case in protocol["lineups"]):
            policy_names.add("expert")
        self.lookups = {name: heuristic_utils.load_heuristic_params_from_json(name)
                        for name in sorted(policy_names)}
        presets = modules["heuristic_loader"].parent / "parameters"
        self.provenance = {
            "checkout": str(repo),
            "revision": revision,
            **{name: str(path) for name, path in modules.items()},
            "heuristic_presets": {name: str(presets / f"{name}.json") for name in self.lookups},
        }
        self.scaling = scaling
        if scaling is not None and list(observation_layout(len(self.env.unit_keys), obs_dim)) != scaling["fields"]:
            raise ValueError("TABX evaluation observation fields do not match the train scales")

    def reset(self, task, seed):
        self.key, key = self.jax.random.split(self.jax.random.key(seed))
        self.obs, self.state = self.reset_fn(key, self.params[task])
        self.targets = {unit: self.empty_target() for unit in self.env.unit_keys}

    def observe(self):
        state = self.state["state"]
        obs = np.stack([np.asarray(self.obs[unit], dtype=np.float32) for unit in self.allies])
        preprocess_obs(obs, self.scaling)
        avail = self.avail_fn(self.state)
        can_act = np.stack([np.asarray(avail[unit], dtype=bool) for unit in self.allies])
        alive = np.array([bool(np.asarray(state[unit].status.is_alive).item()) and
                          not bool(np.asarray(state[unit].status.is_disabled).item()) for unit in self.allies])
        return obs, can_act, alive

    def actions(self, controlled, replacement_slots, policy_tier, focal_policy="maicc"):
        replacements = {self.allies[i]: policy_tier for i in replacement_slots}
        heuristic = {unit: self.enemy_policy for unit in self.enemies}
        if focal_policy == "expert":
            heuristic.update(dict.fromkeys(self.allies, "expert"))
        heuristic.update(replacements)
        self.key, key = self.jax.random.split(self.key)
        keys = self.jax.random.split(key, len(self.env.unit_keys))
        selected = {}
        for unit, key in zip(self.env.unit_keys, keys):
            if unit in heuristic:
                action, self.targets[unit] = self.heuristic(
                    key, self.obs[unit], self.targets[unit], self.env.num_agents, self.env.max_n_zone,
                    self.lookups[heuristic[unit]], self.state["physics_params"])
                selected[unit] = self.jnp.asarray(action, dtype=self.jnp.int32).reshape(())
            else:
                selected[unit] = self.jnp.asarray(controlled[unit], dtype=self.jnp.int32)
        return self.jax.block_until_ready(selected)

    def step(self, actions):
        self.key, key = self.jax.random.split(self.key)
        self.obs, self.state, rewards, dones, info = self.jax.block_until_ready(
            self.step_fn(key, self.state, actions))
        timeout = bool(np.asarray(info["truncation"]).reshape(-1)[0])
        done = bool(np.asarray(dones["__all__"]))
        win = bool(np.asarray(info["is_win"]).reshape(-1)[0])
        return float(np.asarray(rewards)[0]), done, timeout, win


def load_protocol(path, n_agents, limit):
    protocol = json.loads(Path(path).read_text())
    if protocol["episode_limit"] != limit or not 1 <= protocol["long_episode_min"] <= limit:
        raise ValueError("Validation protocol has incompatible duration limits")
    if not protocol["tabx_revision"] or not protocol["reference_policy"] or not protocol["lineups"]:
        raise ValueError("Validation needs a pinned TABX revision, reference policy and lineups")
    seen = set()
    paired = {}
    for case in protocol["lineups"]:
        case["task"] = str(case["task"])
        focal = case.setdefault("focal_policy", "maicc")
        key = (case["task"], case["lineup"], focal, case["online_memory"])
        seen_lineup = case.get("teammate_lineup_seen")
        if focal not in ("maicc", "expert") or (focal == "expert" and case["online_memory"]):
            raise ValueError(f"Invalid focal policy or memory setting: {case}")
        if seen_lineup is not None and not isinstance(seen_lineup, bool):
            raise ValueError(f"teammate_lineup_seen must be boolean or null: {case}")
        slots = case["replacement_slots"]
        seeds = case["seeds"]
        if (key in seen or not isinstance(case["online_memory"], bool)
                or len(set(slots)) != len(slots) or not all(0 <= i < n_agents for i in slots)
                or len(slots) >= n_agents or bool(slots) != bool(case["policy_tier"])
                or not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds)):
            raise ValueError(f"Invalid or duplicate validation lineup: {case}")
        seen.add(key)
        setup = (slots, case["policy_tier"], seeds, seen_lineup)
        if paired.setdefault(key[:2], setup) != setup:
            raise ValueError(f"Paired cases must share slots, replacement policy, seeds and lineup provenance: {key[:2]}")
        length = protocol["reference_lengths"][case["task"]]
        if not 1 <= length <= limit:
            raise ValueError(f"Bad historical reference length for {case['task']}")
    return protocol


def soft_policy_actions(logits, legal, epsilon, draws):
    masked = logits.masked_fill(~th.as_tensor(legal, device=logits.device), -th.inf)
    probs = masked.softmax(-1).cpu().numpy()
    cdf = probs.cumsum(axis=1)
    cdf[:, -1] = 1
    sampled = (cdf <= draws[1, :, None]).sum(axis=1)
    # Select the actual legal action if rounding put the inverse CDF on trailing zero mass.
    legal_last = (legal * np.arange(legal.shape[1])).max(axis=1)
    sampled = np.minimum(sampled, legal_last)
    return np.where(draws[0] < epsilon, sampled, masked.argmax(-1).cpu().numpy())


@th.inference_mode()
def rollouts(model, memory, config, env, protocol, device, checkpoint, step, directory):
    model.eval()
    latency, retrieval = Latency(device), Metrics()
    rows = []
    limit = config["episode_limit"]
    schedule = DecayThenFlatSchedule(1, 0.001, 1, decay="exp")
    for case in protocol["lineups"]:
        memory.online.clear()
        task, slots, seeds = case["task"], case["replacement_slots"], case["seeds"]
        online = case["online_memory"]
        focal = case["focal_policy"]
        for number, seed in enumerate(seeds, 1):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
            action_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            epsilon = float(schedule.eval((number - 1) / len(seeds)))
            episode_retrieval = Metrics()
            env.reset(task, seed)
            observations, action_history, rewards, terminal, alive_history = [], [], [], [], []
            for t in range(limit):
                prefix = BUCKETS[t // 128]
                latency.bucket = prefix
                draws = action_rng.random((2, len(env.allies)))
                with latency.measure("environment_observation"):
                    obs, available, alive = env.observe()
                if t == 0:
                    if any(not alive[i] for i in slots) or not any(alive[i] for i in range(len(alive)) if i not in slots):
                        raise ValueError(f"Lineup {case['lineup']} has inactive replacement slots or no focal allies")
                observations.append(obs)
                alive_history.append(alive)
                action_history.append(np.zeros(len(alive), dtype=np.int64))
                rewards.append(0.0)
                terminal.append(False)
                ep = Trajectory(np.asarray(observations), np.asarray(action_history), np.asarray(rewards, dtype=np.float32),
                                np.asarray(terminal), np.asarray(alive_history))
                controlled = {unit: env.idle for unit in env.allies}
                agents = [i for i in np.flatnonzero(alive) if i not in slots]
                if agents and focal == "maicc":
                    queries = [Query(ep, int(i), t) for i in agents]
                    with latency.measure("dem_encode", cuda=True):
                        keys, _ = memory.encode_episodes(model, [ep], online_query=True)
                    contexts = memory.retrieve(queries, keys[0, t, agents], episode_retrieval,
                                               online_limit=len(seeds) if online else 0, rng=rng, latency=latency)
                    with latency.measure("dt_inference", cuda=True):
                        inputs, tokens, valid = decision_batch(queries, contexts, config, device, evaluation=True)
                        logits = model("dt", *inputs)
                        actions = soft_policy_actions(logits, available[agents], epsilon, draws[:, agents])
                    retrieval.add(prefix + "/dem_input_tokens", len(alive) * (t + 1) * 3)
                    retrieval.add(prefix + "/dem_valid_tokens", ep.alive.sum() * 3)
                    retrieval.add(prefix + "/dt_input_tokens", tokens * len(agents))
                    retrieval.add(prefix + "/dt_valid_tokens", valid.sum())
                    controlled.update((env.allies[i], action) for i, action in zip(agents, actions))
                with latency.measure("teammate_policy"):
                    actions = env.actions(controlled, slots, case["policy_tier"], focal)
                with latency.measure("environment_step" if env.stepped else "environment_step_cold"):
                    reward, done, timeout, win = env.step(actions)
                env.stepped = True
                rewards[-1] = reward
                terminal[-1] = done and not timeout
                action_history[-1] = np.array([int(actions[unit]) for unit in env.allies])
                if done or timeout:
                    break
            latency.bucket = None
            retrieval.merge(episode_retrieval)
            hits = [episode_retrieval.values[f"{bucket}/online_hit_ratio"] for bucket in BUCKETS]
            online_hits, retrieved = map(sum, zip(*hits))
            timeout = timeout or not done
            reference_length = protocol["reference_lengths"][task]
            row = dict(checkpoint=str(checkpoint), optimizer_step=step, task=task, seed=seed,
                       lineup=case["lineup"], replacement_slots=slots, policy_tier=case["policy_tier"],
                       focal_policy=focal, task_seen=task in memory.records.by_task,
                       teammate_lineup_seen=case.get("teammate_lineup_seen"),
                       sampling_probability=epsilon if focal == "maicc" else None,
                       online_hit_ratio=online_hits / retrieved if retrieved else None,
                       action_trace_sha256=sha256(np.asarray(action_history, dtype="<i8").tobytes()).hexdigest(),
                       lineup_episode=number, online_memory=online, win=win, **{"return": sum(rewards)},
                       episode_length=len(rewards), timeout=timeout, reference_length=reference_length,
                       long_group=reference_length >= protocol["long_episode_min"], index_version=memory.version)
            append_json(directory / "episodes.jsonl", row)
            rows.append(row)
            if online:
                with latency.measure("online_index_dem_encode", cuda=True):
                    ep = Trajectory(np.asarray(observations), np.asarray(action_history), np.asarray(rewards, dtype=np.float32),
                                    np.asarray(terminal), np.asarray(alive_history))
                    memory.insert(model, ep)
    memory.online.clear()
    timings = latency.summary()
    for module in ("dem_encode", "faiss_retrieval", "dt_inference"):
        timings.setdefault(f"385-512/{module}", {"count": 0})
    return summarize(rows), timings, retrieval


def summarize(rows):
    groups = defaultdict(list)
    sequences = {}
    for row in rows:
        mode = ("expert" if row["focal_policy"] == "expert" else
                "memory_on" if row["online_memory"] else "memory_off")
        mixed = bool(row["replacement_slots"])
        groups[(mode, "mixed" if mixed else "full_team")].append(row)
        if row["long_group"]:
            groups[(mode, "long_group")].append(row)
            if not mixed:
                groups[(mode, "long_full_team")].append(row)
        if mixed:
            if row["lineup_episode"] == 1:
                groups[(mode, "mixed_first")].append(row)
            key = (row["task"], row["lineup"], mode)
            first = sequences.setdefault(key, row["win"])
            condition = f"{','.join(map(str, row['replacement_slots']))}/{row['policy_tier']}"
            for group in ("mixed_recovery", f"mixed_recovery/{condition}",
                          f"lineups/{row['task']}/{row['lineup']}"):
                groups[(mode, f"{group}/episode_{row['lineup_episode']}")].append(
                    dict(row, recovery_delta=int(row["win"]) - int(first)))
    return {
        f"{mode}/{group}": {
            "episodes": len(entries),
            "win_rate": float(np.mean([e["win"] for e in entries])),
            "timeout_rate": float(np.mean([e["timeout"] for e in entries])),
            **({"delta_from_first": float(np.mean([e["recovery_delta"] for e in entries]))}
               if "recovery_delta" in entries[0] else {}),
        }
        for (mode, group), entries in groups.items()
    }
