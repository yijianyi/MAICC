"""Record actual ranked hits and replay the live query without target leakage."""

import numpy as np

from ..data import Trajectory
from ..memory import Query, decision_batch


class Recorder:
    def __init__(self, k):
        self.online = np.zeros((10, k), bool)
        self.source = np.full((10, k), -1, np.int64)
        self.agent = np.full_like(self.source, -1)

    def record(self, query, online, hits):
        for j, (source, agent) in enumerate(hits):
            i = query.agent, j
            self.online[i] = online
            self.source[i] = source
            self.agent[i] = agent

    def fields(self, queries, contexts):
        lengths = np.zeros_like(self.source)
        for q, row in zip(queries, contexts):
            lengths[q.agent, : len(row)] = [ep.length for ep, _ in row]
        return {
            "retrieval/" + k: v
            for k, v in {
                "source": self.source,
                "agent": self.agent,
                "online": self.online,
                "valid": self.source >= 0,
                "context_length": lengths,
            }.items()
        }


def trajectory(data):
    return Trajectory(
        data["frames/obs_model"],
        data["transitions/actions_behavior"],
        data["transitions/reward"],
        data["transitions/terminated"],
        data["frames/alive"],
        dt_targets=data.get("teacher/actions_reference"),
    )


def query_at(ep, t, agent):
    # Only the observation at t has occurred. Keep all previous behavior, including disagreements.
    sl = slice(t + 1)
    prefix = Trajectory(
        ep.obs[sl],
        ep.actions[sl].copy(),
        ep.rewards[sl].copy(),
        ep.terminated[sl].copy(),
        ep.alive[sl],
        dt_targets=ep.labels[sl],
    )
    prefix.actions[t] = 0
    prefix.rewards[t] = 0
    prefix.terminated[t] = False
    return Query(prefix, agent, t)


def restore(data, t, agent, memory, online):
    idx = t, agent
    if not data["teacher/valid"][idx]:
        raise ValueError("Inactive expert query")
    q = query_at(trajectory(data), t, agent)
    contexts = []
    valid = data["retrieval/valid"][idx]
    if len(valid) != memory.config["k"] or not np.array_equal(valid, np.arange(len(valid)) < valid.sum()):
        raise ValueError("Invalid retrieval padding")
    for j in np.flatnonzero(valid):
        at = t, agent, j
        src = int(data["retrieval/source"][at])
        slot = int(data["retrieval/agent"][at])
        if src < 0:
            raise ValueError("Negative context source")
        if data["retrieval/online"][at]:
            ep = online(src)
        else:
            if data["keys"].get(str(src)) != memory.records.episodes[src].key:
                raise ValueError(f"Changed offline episode {src}")
            ep = memory.load_offline(src)
        if (
            ep.length != data["retrieval/context_length"][at]
            or not 0 <= slot < ep.alive.shape[1]
            or t >= ep.length
            or not ep.alive[t, slot]
        ):
            raise ValueError(f"Invalid context at {at}")
        contexts.append((ep, slot))
    return q, contexts, float(data["student/rtg"][idx])


def live_batch(items, config, device):
    queries, contexts, targets = zip(*items)
    args, _, _ = decision_batch(queries, contexts, config, device, evaluation=True)
    rtg = args[-1][range(len(items)), args[-2], 0]
    if not np.allclose(rtg.cpu().numpy(), targets, rtol=0, atol=1e-6):
        raise ValueError("Recorded RTG differs from live prefix")
    return queries, args
