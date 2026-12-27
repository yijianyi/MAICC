"""Protocol-ordered tasks with one independent online history per live slot."""

import resource
from collections import Counter, deque
from copy import copy
from time import perf_counter

import numpy as np
import torch as th

from src.components.epsilon_schedules import DecayThenFlatSchedule
from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE

from ..data import BUCKETS, Trajectory
from ..evaluate import summarize
from ..metrics import Latency, Metrics
from . import trace
from .env_batch import EnvBatch, compiled_batch
from .inference import infer
from .options import selected


class TaskSlot:
    def __init__(self, index, case, base, env):
        self.index = index
        self.task, self.seeds = case["task"], case["seeds"]
        self.env = copy(env)
        self.memory = copy(base)
        self.memory.online = []
        self.memory.offline_index = base.offline_index
        self.memory.load_offline = base.load_offline
        self.number = 0
        self.seen = set()
        self.metrics = Metrics()
        self.rows = []
        self.reset = True

    def start(self, options, config):
        self.reset = False
        self.number += 1
        self.seed = self.seeds[self.number - 1]
        self.t = 0
        self.stats = Counter()
        self.first = {}
        self.initial = None
        self.enemy_counts = Counter()
        self.detail = selected(options, self.task, self.number)
        self.steps, self.frames, self.events, self.contexts = [], [], [], {}
        self.rng, self.action_rng = [
            np.random.default_rng(np.random.SeedSequence([self.seed, i])) for i in range(2)
        ]
        schedule = DecayThenFlatSchedule(1, 0.001, 1, decay="exp")
        self.epsilon = (
            0.0
            if options["action_mode"] == "greedy"
            else float(schedule.eval((self.number - 1) / len(self.seeds)))
        )
        n = config["episode_limit"]
        a = len(self.env.allies)
        self.buffers = (
            np.empty((n, a, 378), np.float32),
            np.zeros((n, a), np.int64),
            np.zeros(n, np.float32),
            np.zeros(n, bool),
            np.empty((n, a), bool),
        )
        self.rewards = []

    def prepare(self, observation):
        obs, self.available, alive = observation
        self.buffers[0][self.t] = obs
        self.buffers[4][self.t] = alive
        self.ep = Trajectory(*(a[: self.t + 1] for a in self.buffers))
        self.agents = np.flatnonzero(alive)
        self.draws = self.action_rng.random((2, len(alive)))
        self.controlled = dict.fromkeys(self.env.allies, self.env.idle)
        self.step_data = {}

    def advance(self, actions, result):
        reward, done, timeout, _ = result
        self.ep.actions[-1] = [actions[u] for u in self.env.allies]
        self.ep.rewards[-1] = reward
        self.ep.terminated[-1] = done and not timeout
        self.rewards.append(reward)
        trace.after_step(self, done, timeout)
        self.t += 1
        if not done and self.t == len(self.buffers[2]):
            raise RuntimeError(f"TABX did not end task {self.task} seed {self.seed}")
        return done

    def finish(self, writer, opts, checkpoint, step, result):
        _, _, timeout, win = result
        mode = getattr(self.env, "reward_mode", LEGACY)
        stats = self.stats
        for key in (
            "queries",
            "valid_hits",
            "requested_slots",
            "padding",
            "online_hits",
            "offline_hits",
            "same_task_seed_hit",
            "online_selected",
            "online_eligible",
        ):
            stats.setdefault(key, 0)
        if "attack_opportunity" in stats:
            stats["attack_metrics_version"] = 2
        row = dict(
            checkpoint=str(checkpoint),
            optimizer_step=step,
            task=self.task,
            seed=self.seed,
            action_mode=opts["action_mode"],
            seed_mode=opts["seed_mode"],
            task_episode=self.number,
            enemy_policy=self.env.enemy_policy,
            sampling_probability=self.epsilon,
            online_hit_ratio=stats["online_hits"] / stats["valid_hits"] if stats["valid_hits"] else None,
            win=win,
            episode_length=self.t,
            timeout=timeout,
            reward_mode=mode,
            initial_lineup=self.initial,
            ally_actions=[stats[f"action_{i}"] for i in range(8)],
            enemy_actions=[self.enemy_counts[i] for i in range(8)],
            first_contact=self.first.get("contact"),
            first_death=self.first.get("death"),
            **stats,
            **{"return": sum(self.rewards)},
        )
        if mode == POSITIVE_ALIVE:
            total = row["return"]
            combat = self.env.last_combat_stats
            if (
                not combat
                or min(self.rewards) < 0
                or not (total == 2 if win else 0 <= total <= 1)
                or total != combat["dense_sum"] + combat["win_bonus"]
            ):
                raise ValueError(f"Invalid positive return for task {self.task}, seed {self.seed}")
            row.update(combat)
        writer.episode(self, row)
        self.rows.append(row)


@th.inference_mode()
def run_evaluation(model, memory, config, env, protocol, opts, writer, device, checkpoint, step):
    if config.get("tabx_reward_mode", LEGACY) != getattr(env, "reward_mode", LEGACY):
        raise ValueError("Rollout reward mode does not match checkpoint configuration")
    model.eval()
    cached = memory.offline_index.cache_info()
    start = perf_counter()
    latency = Latency(device)
    batch = (compiled_batch if hasattr(env, "jax") else EnvBatch)(env, opts["slots"])
    queue = deque((i, c) for i, c in enumerate(protocol["tasks"]) if c["task"] not in writer.completed)
    slots = []
    steps = cycles = episodes = 0
    warm = None
    while slots or queue:
        writer.check()
        while queue and len(slots) < opts["slots"]:
            slots.append(TaskSlot(*queue.popleft(), memory, env))
        fresh = [s for s in slots if s.reset]
        if fresh:
            for s in fresh:
                s.start(opts, config)
            with latency.measure("reset"):
                batch.reset(fresh)
            writer.progress(slots)
        envs = [s.env for s in slots]
        latency.bucket = BUCKETS[slots[0].t // 128] if len(slots) == 1 else None
        with latency.measure("environment_observation"):
            for s, obs in zip(slots, batch.observe(envs)):
                s.prepare(obs)
        infer(slots, model, config, device, opts, latency)
        with latency.measure("enemy_actions"):
            actions = batch.actions(slots)
        with latency.measure("snapshot"):
            for s, a in zip(slots, actions):
                trace.before_step(s, a, batch)
        with latency.measure("environment_step" if cycles else "environment_step_cold"):
            results = batch.step(envs, actions)
        steps += len(slots)
        cycles += 1
        for s, a, result in zip(slots.copy(), actions, results):
            if not s.advance(a, result):
                continue
            episodes += 1
            s.finish(writer, opts, checkpoint, step, result)
            if s.number < len(s.seeds):
                with latency.measure("online_index_dem_encode", cuda=True):
                    s.memory.insert(model, s.ep)
                s.reset = True
            else:
                writer.commit(s)
                slots.remove(s)
        if not warm:
            warm = perf_counter(), steps
    rows, metrics = writer.merge()
    now = perf_counter()
    elapsed = now - start
    timings = latency.summary()
    for module in ("dem_encode", "faiss_retrieval", "dt_inference"):
        timings.setdefault(f"385-512/{module}", {"count": 0})
    timings["performance"] = dict(
        seconds=elapsed,
        steps=steps,
        episodes=episodes,
        steps_per_second=steps / elapsed,
        episodes_per_minute=60 * episodes / elapsed,
        warm_steps_per_second=(steps - warm[1]) / (now - warm[0]) if warm else None,
        average_slots=steps / cycles if cycles else 0,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_cuda_bytes=th.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        index_cache_hits=memory.offline_index.cache_info().hits - cached.hits,
        index_cache_misses=memory.offline_index.cache_info().misses - cached.misses,
        faiss_build_seconds=getattr(memory, "build_seconds", None),
        **writer.performance(),
    )
    return summarize(rows), timings, metrics
