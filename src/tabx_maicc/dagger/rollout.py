"""Greedy MAICC behavior. Each task owns one ordered online memory."""

import numpy as np
import torch

from ..data import Trajectory
from ..memory import Query, decision_batch
from ..metrics import Metrics
from .context import Recorder, live_batch, restore, trajectory
from .dataset import episode_path, read_episode, validate, write_episode
from .relabel import relabel


def raw_observation(env):
    raw = np.stack([np.asarray(env.obs[u], np.float32) for u in env.allies])
    raw[[bool(env.state["state"][u].status.is_disabled.item()) for u in env.allies]] = 0
    return np.nan_to_num(raw, copy=False, nan=0, posinf=0, neginf=0)


def frame(env, obs, legal, alive):
    state = env.state["state"]
    gm = state["game_manager"]
    data = {
        "obs_raw": raw_observation(env),
        "obs_model": obs,
        "avail_actions": legal,
        "alive": alive,
        "visible": np.asarray(gm.visible_matrix, bool).reshape(20, 20)[:10],
        "attackable": np.asarray(gm.attackable_matrix, bool).reshape(20, 20)[:10],
        "target": np.asarray(gm.attack_target).reshape(20)[:10],
    }
    for key in ("is_disabled", "cooldown", "attack_cooldown", "attack_type", "unit_id"):
        data[key] = np.array([getattr(state[u].status, key).item() for u in env.allies])
    data["present"] = ~data.pop("is_disabled").astype(bool)
    return {"frames/" + k: v for k, v in data.items()}


class DAggerCollector:
    def __init__(self, model, memory, env, root):
        self.model = model
        self.memory = memory
        self.env = env
        self.root = root
        self.config = memory.config

    @torch.no_grad()
    def collect_episode(self, meta, limit_online):
        env, memory = self.env, self.memory
        env.reset(meta["task_id"], meta["seed"])
        rng = np.random.default_rng(np.random.SeedSequence([meta["seed"], 0]))
        limit = self.config["episode_limit"]
        obs = np.empty((limit, 10, 378), np.float32)
        actions = np.zeros((limit, 10), np.int64)
        rewards = np.zeros(limit, np.float32)
        terminal = np.zeros(limit, bool)
        alive = np.empty((limit, 10), bool)
        rows = []
        metrics = Metrics()
        for t in range(limit):
            obs[t], legal, alive[t] = env.observe()
            legal[~alive[t]] = False
            legal[~alive[t], 7] = True
            row = frame(env, obs[t], legal, alive[t])
            sl = slice(t + 1)
            ep = Trajectory(obs[sl], actions[sl], rewards[sl], terminal[sl], alive[sl])
            ids = np.flatnonzero(alive[t])
            queries = [Query(ep, int(a), t) for a in ids]
            recorder = Recorder(self.config["k"])
            contexts = []
            logits = np.zeros((10, 8), np.float32)
            probs = np.eye(8, dtype=np.float32)[np.full(10, 7)]
            rtg = np.zeros(10, np.float32)
            if queries:
                keys, _ = memory.encode_episodes(self.model, [ep], online_query=True)
                contexts = memory.retrieve(
                    queries, keys[0, t, ids], metrics, online_limit=limit_online, rng=rng, observer=recorder
                )
                args, _, _ = decision_batch(queries, contexts, self.config, memory.device, evaluation=True)
                scores = self.model("dt", *args)
                if not scores.isfinite().all() or not legal[ids].any(-1).all():
                    raise ValueError(f"Invalid student policy at t={t}")
                logits[ids] = scores.cpu().numpy()
                mask = torch.as_tensor(legal[ids], device=scores.device)
                probs[ids] = scores.masked_fill(~mask, -torch.inf).softmax(-1).cpu().numpy()
                rtg[ids] = args[-1][:, -1, 0].cpu().numpy()
            row.update(recorder.fields(queries, contexts))
            actions[t] = np.where(legal, logits, -np.inf).argmax(-1)
            selected = env.actions(dict(zip(env.allies, actions[t])))
            reward, done, timeout, win = env.step(selected)
            rewards[t] = reward
            terminal[t] = done and not timeout
            attacking = np.array([env.state["state"][u].is_attacking.item() for u in env.allies], bool)
            row.update(
                {
                    "student/logits": logits,
                    "student/probabilities": probs,
                    "student/rtg": rtg,
                    "transitions/actions_behavior": actions[t],
                    "transitions/reward": rewards[t],
                    "transitions/terminated": terminal[t],
                    "transitions/timeout": timeout,
                    "transitions/done": done,
                    "transitions/hit": attacking
                    & row["frames/attackable"][np.arange(10), row["frames/target"]],
                }
            )
            rows.append(row)
            if done:
                break
        else:
            raise RuntimeError(f"TABX did not terminate: {meta}")
        data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        offline = data["retrieval/valid"] & ~data["retrieval/online"]
        data["keys"] = {
            str(i): memory.records.episodes[i].key for i in np.unique(data["retrieval/source"][offline])
        }
        data["meta"] = dict(meta, episode_length=len(rows), is_win=win, **env.last_combat_stats)
        return data

    @torch.no_grad()
    def check_replay(self, data):
        def online(src):
            return self.memory.online[src][0]

        # Preserve the rollout batch and compact padding to avoid GPU kernel differences.
        valid = data["teacher/valid"]
        steps = np.flatnonzero(valid.any(-1))
        if not len(steps):
            return
        for t in np.unique(steps[[0, -1]]):
            agents = np.flatnonzero(valid[t])
            items = [restore(data, t, a, self.memory, online) for a in agents]
            _, args = live_batch(items, self.config, self.memory.device)
            actual = self.model("dt", *args).cpu().numpy()
            expected = data["student/logits"][t, agents]
            if not np.allclose(actual, expected, rtol=1e-4, atol=1e-4):
                i, j = np.unravel_index(np.abs(actual - expected).argmax(), actual.shape)
                raise ValueError(
                    f"DT replay differs t={t} agent={agents[i]} action={j} expected={expected[i, j]} actual={actual[i, j]}"
                )

    @torch.no_grad()
    def collect_task(self, r, task, seeds, step, coach, identity):
        self.model.eval()
        self.memory.online.clear()
        entries = []
        for number, seed in enumerate(seeds, 1):
            meta = {
                "task_id": task,
                "round_id": r,
                "episode_id": number,
                "seed": seed,
                "checkpoint_step": step,
                "coach_step": identity["step"],
                "coach_checkpoint": identity["checkpoint"],
                "train_version": self.memory.records.version,
                "index_version": self.memory.version,
            }
            path = episode_path(self.root, r, task, number)
            pending = path.with_suffix(".raw")
            if path.exists():
                data = read_episode(path, meta)
                validate(data)
            else:
                if pending.exists():
                    data = read_episode(pending, meta)
                else:
                    data = self.collect_episode(meta, len(seeds))
                    write_episode(pending, data)
                relabel(coach, data)
                validate(data)
                self.check_replay(data)
                write_episode(path, data)
                pending.unlink()
            # Reinsert completed behavior on resume in the same order as a fresh run.
            self.memory.insert(self.model, trajectory(data))
            entries.append(data["meta"])
            print(
                f"round={r} task={task} episode={number}/{len(seeds)} win={data['meta']['is_win']}", flush=True
            )
        self.memory.online.clear()
        return entries
