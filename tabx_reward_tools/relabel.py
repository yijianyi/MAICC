"""Batched JAX replay and task-level checks for a single input shard at a time."""

from dataclasses import asdict, dataclass

import jax
import numpy as np

from src.tabx_reward.core import replay
from .reader import LIMIT, TEAMS, read_shard


@jax.jit
def _rewards(hp, alive, present, done, winners, valid):
    _, rewards, _ = jax.vmap(replay, in_axes=(0, 0, 0, None, 0, 0, 0))(
        hp, alive, present, TEAMS, done, winners, valid)
    return rewards


def convert(episodes):
    """Pad only for compilation. The file always contains exactly sum(length) rewards."""
    hp = np.zeros((len(episodes), LIMIT + 1, len(TEAMS)), np.float32)
    alive = np.zeros_like(hp, dtype=bool)
    lengths = np.array([ep.length for ep in episodes])
    for i, ep in enumerate(episodes):
        hp[i, :ep.length + 1] = ep.hp
        alive[i, :ep.length + 1] = ep.alive
    present = np.stack([ep.present for ep in episodes])
    winners = np.array([[ep.win, ep.winner == 1] for ep in episodes])
    steps = np.arange(1, LIMIT + 1)
    done = steps == lengths[:, None]
    valid = steps <= lengths[:, None]
    issued = np.asarray(_rewards(hp, alive, present, done, winners, valid))
    totals = issued.sum(axis=1, dtype=np.float64)
    for i, ep in enumerate(episodes):
        if (not np.isfinite(issued[i]).all() or (issued[i] < 0).any() or issued[i, ep.length:].any()
                or not np.where(winners[i], totals[i] == 2, totals[i] <= 1).all()
                or not np.array_equal(issued[i, :, 0].cumsum() > 1.9, (steps >= ep.length) & ep.win)):
            raise ValueError(f"Invalid issued rewards or Completion for seed {ep.seed}")
    return issued[:, :, 0][valid]


@dataclass
class Summary:
    shards: int = 0
    episodes: int = 0
    steps: int = 0
    wins: int = 0
    timeout_wins: int = 0
    old_completion: int = 0
    completion: int = 0
    negative_steps: int = 0
    loss_returns: float = 0
    old_step_error: float = 0
    final_hp_error: float = 0
    old_return_error: float = 0

    def add(self, episodes, rewards):
        self.shards += 1
        self.episodes += len(episodes)
        self.steps += len(rewards)
        start = 0
        for ep in episodes:
            values = rewards[start:start + ep.length]
            total = float(values.sum(dtype=np.float64))
            self.wins += ep.win
            self.timeout_wins += ep.timeout and ep.win
            self.old_completion += int(ep.old_rewards.sum() > 1.9)
            self.completion += int(total > 1.9)
            self.negative_steps += int((values < 0).sum())
            if not ep.win:
                self.loss_returns += total
            self.old_step_error = max(self.old_step_error, ep.old_step_error)
            self.final_hp_error = max(self.final_hp_error, ep.final_hp_error)
            self.old_return_error = max(self.old_return_error, ep.old_return_error)
            start += ep.length

    def row(self):
        values = asdict(self)
        losses = self.episodes - self.wins
        total = values.pop("loss_returns")
        values["mean_loss_return"] = total / losses if losses else None
        return values


def process(sources, tasks, visit=None):
    """Stream bounded batches and retain only split membership and summary statistics."""
    summaries, totals, keys = {}, {}, {}
    seen = set()
    for source in sources:
        task, tier, _ = source.shard.identity
        try:
            episodes = read_shard(source, tasks)
            for ep in episodes:
                key = f"{source.collection}/seed-{ep.seed}"
                if key in seen:
                    raise ValueError(f"Duplicate or overlapping episode {key}")
                seen.add(key)
                keys.setdefault(source.split, []).append(key)
            rewards = convert(episodes)
            summaries.setdefault((source.split, task, tier), Summary()).add(episodes, rewards)
            totals.setdefault(source.split, Summary()).add(episodes, rewards)
            if visit is not None:
                visit(source, episodes, rewards)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"{source.relative} task={task}: {error}") from error
    rows = [dict(split=split, task=task, tier=tier, **summary.row())
            for (split, task, tier), summary in sorted(summaries.items())]
    return {"splits": {k: v.row() for k, v in totals.items()}, "by_task_tier": rows}, keys
