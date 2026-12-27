"""Evaluate a full MAICC team against the pinned TABX Medium policy."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np
import torch as th

from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, resolve_spec

from .data import observation_layout, preprocess_obs
from .tabx_tasks import load_task_params


MAICC_ROOT = Path(__file__).resolve().parents[2]
ENEMY_POLICY = "medium"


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
    def __init__(self, repo, bank_path, protocol, schema, limit, scaling=None, *, reward_mode=LEGACY):
        import src

        resolve_spec(reward_mode)
        self.reward_mode = reward_mode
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
        if reward_mode == POSITIVE_ALIVE:
            from .reward_wrapper import TABXPositiveAliveWrapper
            self.env = TABXPositiveAliveWrapper(self.env)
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
        self.last_combat_stats = None
        self.key, key = self.jax.random.split(self.jax.random.key(seed))
        self.reset_key = key
        self.obs, self.state = self.reset_fn(key, self.params[task])
        self.targets = {unit: self.empty_target() for unit in self.env.unit_keys}

    def is_active(self, unit):
        status = self.state["state"][unit].status
        return bool(status.is_alive.item()) and not bool(status.is_disabled.item())

    def observe(self):
        obs = np.stack([np.asarray(self.obs[unit], dtype=np.float32) for unit in self.allies])
        preprocess_obs(obs, self.scaling)
        avail = self.avail_fn(self.state)
        self.avail = avail
        can_act = np.stack([np.asarray(avail[unit], dtype=bool) for unit in self.allies])
        alive = np.array([self.is_active(unit) for unit in self.allies])
        return obs, can_act, alive

    def actions(self, controlled):
        self.key, key = self.jax.random.split(self.key)
        keys = self.jax.random.split(key, len(self.env.unit_keys))
        self.enemy_keys = keys[len(self.allies):]
        self.old_targets = self.targets.copy()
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
        self.step_key = key
        return self.accept_step(self.jax.block_until_ready(self.step_fn(key, self.state, actions)))

    def accept_step(self, result):
        self.obs, self.state, rewards, dones, info = result
        self.transition = rewards, dones, info
        timeout = bool(np.asarray(info["truncation"]).reshape(-1)[0])
        done = bool(np.asarray(dones["__all__"]))
        win = bool(np.asarray(info["is_win"]).reshape(-1)[0])
        if self.reward_mode == POSITIVE_ALIVE:
            if not bool(info["reward_inputs_valid"]):
                raise ValueError("Invalid TABX team mask, non-finite unit HP or non-finite reward")
            if done:
                # Pull only the two-team aggregates, once per episode.
                components, alive, hp, deaths, dense, bonus = self.jax.device_get((
                    self.state["positive_alive"].component_sums, info["alive_fraction"], info["hp_fraction"],
                    info["deaths"], info["cumulative_dense_reward"], info["done_reward"]))
                self.last_combat_stats = {
                    "ally_alive_ratio": float(alive[0]), "ally_hp_ratio": float(hp[0]),
                    "ally_deaths": int(deaths[0]), "enemy_deaths": int(deaths[1]),
                    "damage_sum": float(components[0, 0]), "kill_sum": float(components[1, 0]),
                    "alive_sum": float(components[2, 0]), "dense_sum": float(dense[0]),
                    "win_bonus": float(bonus[0]),
                }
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


def policy_details(logits, legal, epsilon, draws):
    if not legal.any(axis=1).all():
        raise ValueError("Active unit without legal actions")
    masked = logits.masked_fill(~th.as_tensor(legal, device=logits.device), -th.inf)
    probs = masked.softmax(-1).cpu().numpy()
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite action probabilities")
    cdf = probs.cumsum(axis=1)
    cdf[:, -1] = 1
    sampled = (cdf <= draws[1, :, None]).sum(axis=1)
    # Select the actual legal action if rounding put the inverse CDF on trailing zero mass.
    legal_last = (legal * np.arange(legal.shape[1])).max(axis=1)
    sampled = np.minimum(sampled, legal_last)
    greedy = masked.argmax(-1).cpu().numpy()
    branch = draws[0] < epsilon
    chosen = np.where(branch, sampled, greedy)
    behavior = epsilon * probs + (1 - epsilon) * np.eye(probs.shape[1])[greedy]
    idx = np.arange(len(chosen))
    top = np.sort(probs, axis=1)
    return dict(logits=logits.cpu().numpy(), masked_logits=masked.cpu().numpy(), legal=legal,
                model_probs=probs, behavior_probs=behavior, greedy=greedy, sampled=sampled,
                branch=branch.astype(int), action=chosen, u_branch=draws[0], u_cdf=draws[1],
                epsilon=np.full(len(chosen), epsilon), selected_model_prob=probs[idx, chosen],
                selected_behavior_prob=behavior[idx, chosen], margin=top[:, -1] - top[:, -2],
                entropy=-(probs * np.log(np.maximum(probs, np.finfo(probs.dtype).tiny))).sum(axis=1))


def soft_policy_actions(logits, legal, epsilon, draws):
    return policy_details(logits, legal, epsilon, draws)["action"]


def rollouts(model, memory, config, env, protocol, device, checkpoint, step, directory):
    from .eval_tools.options import options
    from .eval_tools.scheduler import run_evaluation
    from .eval_tools.writer import Writer

    opts = dict(options(None, protocol), seed_mode="custom")
    with Writer(directory, protocol, opts) as writer:
        result = run_evaluation(model, memory, config, env, protocol, opts, writer, device, checkpoint, step)
        writer.progress([], "complete")
        return result


def summarize(rows):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)

    def score(episodes):
        wins = sum(episode["win"] for episode in episodes)
        return {"wins": wins, "episodes": len(episodes), "win_rate": wins / len(episodes)}

    return {**score(rows), "by_task": {task: score(episodes) for task, episodes in by_task.items()}}
