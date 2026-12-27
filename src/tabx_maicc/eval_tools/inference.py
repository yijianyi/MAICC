"""Live DEM queries, task-local retrieval and bounded DT batches."""

import numpy as np
import torch as th

from ..data import BUCKETS
from ..evaluate import policy_details
from ..memory import Query, decision_batch


def scatter(data, key, idx, values, n=10):
    values = np.asarray(values)
    if key not in data:
        fill = False if values.dtype.kind == "b" else np.nan if values.dtype.kind == "f" else -1
        data[key] = np.full((n, *values.shape[1:]), fill, dtype=values.dtype)
    data[key][idx] = values


def context_name(task, online, source, agent):
    return f"online-{task}-{source + 1}-{agent}" if online else f"offline-{source}-{agent}"


class Observer:
    def __init__(self, slot):
        self.s = slot

    def __call__(self, q, key, online, history, threshold, draw, count, candidates, hits):
        s = self.s
        stats = s.stats
        k = s.memory.config["k"]
        stats.update(
            queries=1,
            requested_slots=k,
            valid_hits=len(hits),
            padding=k - len(hits),
            online_hits=len(hits) if online else 0,
            offline_hits=0 if online else len(hits),
            online_eligible=int(draw is not None),
            online_selected=int(online),
        )
        if s.detail:
            values = {
                "key": key,
                "online": online,
                "history": history,
                "offline_probability": threshold,
                "draw": np.nan if draw is None else draw,
                "eligible": draw is not None,
                "available": count,
                "candidates": 0 if candidates is None else len(candidates[0]),
                "padding": k - len(hits),
            }
            for name, value in values.items():
                scatter(s.step_data, "retrieval/query/" + name, [q.agent], [value])
        if candidates is None:
            return
        sources, sim, returns, scores, individual = candidates
        same = []
        for src, agent in sources[hits]:
            ep = None if online else s.memory.records.episodes[src]
            same.append(bool(ep and ep.task == s.task and ep.h5 and ep.h5.seed == s.seed))
        stats["same_task_seed_hit"] += sum(same)
        if not s.detail:
            return
        pool = s.memory.config["n_candidates"]
        cfg = s.memory.config
        span = cfg["max_return"] - cfg["min_return"]
        team_term = cfg["return_weight"] * (returns - cfg["min_return"]) / span
        individual_term = (
            cfg["individual_return_weight"]
            * (individual * q.trajectory.obs.shape[1] - cfg["min_return"])
            / span
            if online
            else np.zeros_like(team_term)
        )
        fields = {
            "source": sources[:, 0].astype(np.int64),
            "agent": sources[:, 1].astype(np.int64),
            "similarity": sim,
            "team_return": returns,
            "score": scores,
            "similarity_term": (sim + 1) / 2,
            "team_term": team_term,
            "individual_term": individual_term,
            "individual": individual if online else np.full(len(scores), np.nan, np.float32),
            "selected": np.isin(np.arange(len(scores)), hits),
        }
        for name, value in fields.items():
            for group, size, arr in (("hits", k, value[hits]), ("candidates", pool, value)):
                scatter(
                    s.step_data,
                    "retrieval/" + group + "/" + name,
                    [q.agent],
                    [
                        np.pad(
                            arr,
                            (0, size - len(arr)),
                            constant_values={"b": False, "f": np.nan}.get(arr.dtype.kind, -1),
                        )
                    ],
                )
        seeds = []
        for src, _ in sources[hits]:
            ep = None if online else s.memory.records.episodes[src]
            seeds.append(s.seeds[src] if online else ep.h5.seed if ep.h5 else -1)
        for name, value in {
            "seed": seeds + [-1] * (k - len(hits)),
            "valid": np.arange(k) < len(hits),
            "same_task_seed_hit": same + [False] * (k - len(same)),
            "online": [online] * len(hits) + [False] * (k - len(hits)),
        }.items():
            scatter(s.step_data, "retrieval/hits/" + name, [q.agent], [value])

    def context(self, online, source, agent, ep):
        s = self.s
        if not s.detail:
            return
        name = context_name(s.task, online, source, agent)
        if name not in s.seen:
            s.seen.add(name)
            s.contexts[name] = {
                "obs": ep.obs[:, agent].copy(),
                "actions": ep.actions[:, agent].copy(),
                "rewards": ep.rewards.copy(),
                "alive": ep.alive[:, agent].copy(),
                "terminated": ep.terminated.copy(),
            }


def infer(slots, model, config, device, opts, latency):
    live = [s for s in slots if len(s.agents)]
    if not live:
        return
    with latency.measure("dem_encode", cuda=True):
        encoded, _ = live[0].memory.encode_episodes(model, [s.ep for s in live], online_query=True)
    rows = []
    for i, s in enumerate(live):
        queries = [Query(s.ep, int(agent), s.t) for agent in s.agents]
        contexts = s.memory.retrieve(
            queries,
            encoded[i, s.t, s.agents],
            s.metrics,
            online_limit=len(s.seeds),
            rng=s.rng,
            latency=latency,
            observer=Observer(s),
        )
        prefix = BUCKETS[s.t // 128]
        s.metrics.add(prefix + "/dem_input_tokens", len(s.ep.alive[-1]) * (s.t + 1) * 3)
        s.metrics.add(prefix + "/dem_valid_tokens", s.ep.alive.sum() * 3)
        s.logits = {}
        rows.extend((s, q, c) for q, c in zip(queries, contexts))
    size = len(rows)
    if opts["slots"] > 1:
        rows.sort(key=lambda row: sum(ep.length for ep, _ in row[2]) + row[1].t)
        size = opts["dt_query_batch"]
    for start in range(0, len(rows), size):
        batch = rows[start : start + size]
        _, queries, contexts = zip(*batch)
        with latency.measure("dt_inference", cuda=True):
            inputs, tokens, valid = decision_batch(queries, contexts, config, device, evaluation=True)
            logits = model("dt", *inputs)
        widths = [max((c[j][0].length for c in contexts if len(c) > j), default=0) for j in range(config["k"])]
        widths.append(max(q.t + 1 for q in queries))
        if any(slot.detail for slot, _, _ in batch):
            packed_masks = np.packbits(inputs[3].cpu().numpy(), axis=1)
            target_rtg = inputs[-1].squeeze(-1).gather(1, inputs[5][:, None]).cpu().numpy()
        for i, (s, q, c) in enumerate(batch):
            s.logits[q.agent] = logits[i]
            prefix = BUCKETS[q.t // 128]
            s.metrics.add(prefix + "/dt_input_tokens", tokens)
            s.metrics.add(prefix + "/dt_valid_tokens", valid[i])
            if s.detail:
                target = sum(widths[:-1]) + q.t
                # Batch padding is variable, so store the packed mask in a fixed-size row.
                packed = packed_masks[i]
                mask = np.zeros(((config["k"] + 1) * config["episode_limit"] + 7) // 8, np.uint8)
                mask[: len(packed)] = packed
                scatter(s.step_data, "retrieval/query/valid_bits", [q.agent], [mask])
                for name, value in {
                    "widths": widths,
                    "target": target,
                    "rtg": target_rtg[i, 0],
                    "context_lengths": [ep.length for ep, _ in c] + [0] * (config["k"] - len(c)),
                }.items():
                    scatter(s.step_data, "retrieval/query/" + name, [q.agent], [value])
    for s in live:
        a = s.agents
        legal = s.available[a]
        if not legal.any(-1).all():
            raise ValueError(
                f"No legal actions task={s.task} episode={s.number} t={s.t} agents={a[~legal.any(-1)]}"
            )
        details = policy_details(th.stack([s.logits[i] for i in a]), legal, s.epsilon, s.draws[:, a])
        s.controlled.update((s.env.allies[i], act) for i, act in zip(a, details["action"]))
        for name in ("entropy", "margin"):
            s.stats[name + "_sum"] += float(details[name].sum())
        for act in details["action"]:
            s.stats[f"action_{act}"] += 1
        if s.detail:
            for name, value in details.items():
                scatter(s.step_data, "decisions/ally/" + name, a, value)
