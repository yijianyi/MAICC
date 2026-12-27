"""Versioned DEM embeddings and original MAICC cosine/return reranking."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import torch as th

from .data import BUCKETS, Trajectory, collate, digest, trajectory_features


def encoder_version(model):
    checksum = sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith(("DEM.", "EM_obs_embd.", "EM_action_embd.", "EM_post_embd.", "EM_pred_reward.")):
            checksum.update(name.encode())
            checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


@dataclass
class Query:
    trajectory: Trajectory
    agent: int
    t: int
    source: int = -1
    order_seed: int | None = None


class Memory:
    def __init__(self, model, records, config, root, device):
        self.records, self.config, self.device = records, config, device
        self.width = config["n_embd"]
        self.version = digest({"format": 2, "episodes": records.encoder_version,
                               "observation_scaling": config.get("observation_scaling"), "encoder": encoder_version(model),
                               "max_return": config["max_return"], "episode_limit": config["episode_limit"]})
        self.path = Path(root) / f"width-{self.width}" / self.version
        self.online = []

    @th.no_grad()
    def encode_episodes(self, model, episodes, online_query=False):
        obs, actions, rewards, terminated, _, alive = collate(episodes, self.device)
        maximum = self.config["max_return"]
        _, post = trajectory_features(rewards, terminated, maximum)
        if online_query:
            post[..., 2] = (maximum - rewards.cumsum(-1)) < 0.01
            post[th.arange(len(episodes), device=self.device), [ep.length - 1 for ep in episodes]] = 0
        n_agents = obs.shape[2]
        keys, individual = model.encode(obs.transpose(1, 2).flatten(0, 1),
                                        actions.transpose(1, 2).flatten(0, 1),
                                        post.repeat_interleave(n_agents, dim=0),
                                        alive.transpose(1, 2).flatten(0, 1))
        return (keys.unflatten(0, (-1, n_agents)).transpose(1, 2).float().cpu().numpy(),
                individual.unflatten(0, (-1, n_agents)).transpose(1, 2).float().cpu().numpy())

    def build(self, model):
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        model.eval()
        limit = self.config["episode_limit"]
        batch_size = self.config["index_batch_episodes"]
        counts = self.records.steps
        offsets = np.r_[0, counts.cumsum()]
        with TemporaryDirectory(dir=self.path.parent) as work:
            build = Path(work) / "data"
            build.mkdir()
            embeddings = np.lib.format.open_memmap(build / "keys.npy", mode="w+", dtype=np.float32,
                                                   shape=(int(offsets[-1]), self.width))
            sources = np.lib.format.open_memmap(build / "sources.npy", mode="w+", dtype=np.int32,
                                                shape=(int(offsets[-1]), 2))
            returns = np.empty(len(self.records.episodes), dtype=np.float32)
            cursor = offsets[:-1].copy()
            order = sorted(range(len(returns)), key=lambda i: self.records.episodes[i].length)
            for start in range(0, len(order), batch_size):
                ids = order[start:start + batch_size]
                episodes = [self.records.load(i) for i in ids]
                encoded, _ = self.encode_episodes(model, episodes)
                for j, (i, episode) in enumerate(zip(ids, episodes)):
                    returns[i] = episode.rewards.sum()
                    for t in range(episode.length):
                        agents = np.flatnonzero(episode.alive[t])
                        end = cursor[t] + len(agents)
                        embeddings[cursor[t]:end] = encoded[j, t, agents]
                        sources[cursor[t]:end, 0] = i
                        sources[cursor[t]:end, 1] = agents
                        cursor[t] = end
            if not np.array_equal(cursor, offsets[1:]) or len(counts) != limit:
                raise RuntimeError("DEM index candidate counts changed during build")
            embeddings.flush()
            sources.flush()
            np.save(build / "offsets.npy", offsets)
            np.save(build / "returns.npy", returns)
            try:
                build.rename(self.path)
            except OSError:
                if not self.path.is_dir():
                    raise

    def open(self):
        self.offsets = np.load(self.path / "offsets.npy")
        self.keys = np.load(self.path / "keys.npy", mmap_mode="r")
        self.sources = np.load(self.path / "sources.npy", mmap_mode="r")
        self.returns = np.load(self.path / "returns.npy", mmap_mode="r")
        if not np.array_equal(np.diff(self.offsets), self.records.steps):
            raise ValueError(f"Index candidate counts do not match the train split: {self.path}")

    def counts(self):
        counts = np.diff(self.offsets)
        return {name: {"candidates": int(counts[i * 128:(i + 1) * 128].sum()),
                       "per_step": counts[i * 128:(i + 1) * 128].tolist()}
                for i, name in enumerate(BUCKETS)}

    @lru_cache(maxsize=8)
    def offline_index(self, t):
        start, end = self.offsets[t:t + 2]
        return self._index(self.keys[start:end]), self.sources[start:end]

    def _index(self, keys):
        index = faiss.IndexFlatIP(self.width)
        if len(keys):
            keys = np.array(keys, dtype=np.float32, order="C", copy=True)
            if not np.isfinite(keys).all():
                raise ValueError("Non-finite DEM keys")
            faiss.normalize_L2(keys)
            index.add(keys)
        return index

    def insert(self, model, episode):
        keys, individual = self.encode_episodes(model, [episode])
        scores = (individual[0, :-1] * episode.alive[:-1]).sum(axis=0)
        self.online.append((episode, keys[0], scores))

    def retrieve(self, queries, embeddings, metrics, online_limit=0, rng=None, latency=None, exclude_self=None, observer=None):
        k = self.config["k"]
        exclude_self = self.config.get("exclude_query_episode") if exclude_self is None else exclude_self
        all_contexts = []
        faiss_start = len(latency.samples["faiss_query"]) if latency else 0
        for query, key in zip(queries, embeddings):
            t = query.t
            prefix = f"{BUCKETS[t // 128]}/"
            hits = []
            eligible = 0
            with latency.measure("faiss_query") if latency else nullcontext():
                on_ids = [i for i, (ep, _, _) in enumerate(self.online)
                          if t < ep.length and ep.alive[t, query.agent]]
                probability_offline = 0.01 ** min(1, len(self.online) / max(1, online_limit))
                can_sample = online_limit > 0 and len(self.online) >= k and bool(on_ids)
                draw = rng.random() if can_sample else None
                online = can_sample and draw >= probability_offline
                if online:
                    keys = [self.online[i][1][t, query.agent] for i in on_ids]
                    index = self._index(keys)
                    sources = np.column_stack((on_ids, np.full(len(on_ids), query.agent)))
                    returns = np.array([self.online[i][0].rewards.sum() for i in on_ids])
                    individuals = np.array([self.online[i][2][query.agent] for i in on_ids])
                else:
                    index, sources = self.offline_index(t)
                if index.ntotal:
                    key = np.array(key[None], dtype=np.float32, copy=True, order="C")
                    faiss.normalize_L2(key)
                    pool = self.config["n_candidates"]
                    exclude = not online and query.source >= 0 and exclude_self
                    excluded = int(query.trajectory.alive[t].sum()) if exclude else 0
                    eligible = index.ntotal - excluded
                    scores, indices = index.search(key, min(index.ntotal, pool + excluded))
                    similarities, ids = scores[0], indices[0]
                    if exclude:
                        qualified = sources[ids, 0] != query.source
                        similarities, ids = similarities[qualified][:pool], ids[qualified][:pool]
                    available = returns[ids] if online else self.returns[sources[ids, 0]]
                    score = (similarities + 1) / 2
                    if query.source >= 0:
                        score += (similarities < self.config["max_similarity"]) & (available <= query.trajectory.rewards.sum())
                    else:
                        span = self.config["max_return"] - self.config["min_return"]
                        score += self.config["return_weight"] * (available - self.config["min_return"]) / span
                        if online:
                            score += self.config["individual_return_weight"] * (
                                individuals[ids] * query.trajectory.obs.shape[1] - self.config["min_return"]) / span
                    hits = np.argsort(-score)[:k]
            if observer is not None:
                candidates = None
                if index.ntotal:
                    candidates = (sources[ids], similarities, available, score,
                                  individuals[ids] if online else None)
                observer(query, embeddings[len(all_contexts)], online, len(self.online), probability_offline,
                         draw, eligible, candidates, hits)
            metrics.add(prefix + "queries", 1)
            metrics.add(prefix + "valid_candidates", eligible, 1)
            metrics.add(prefix + "offline_candidates", self.offsets[t + 1] - self.offsets[t], 1)
            metrics.add(prefix + "online_candidates", len(on_ids), 1)
            metrics.add(prefix + "candidate_shortage", len(hits) < k)
            metrics.add(prefix + "search_pool_shortage", eligible < self.config["n_candidates"])
            metrics.add(prefix + "padding_hits", k - len(hits))
            if len(hits):
                metrics.add(prefix + "online_hit_ratio", len(hits) if online else 0, len(hits))
            metrics.add(prefix + "online_slot_ratio", len(hits) if online else 0, k)
            entries = []
            original_episodes = set()
            self_hits = 0
            target_hits = 0
            for rank, hit in enumerate(hits, 1):
                source, agent = map(int, sources[ids[hit]])
                original_episodes.add(source)
                metrics.add(prefix + f"top{rank}_similarity", similarities[hit], 1)
                metrics.add(prefix + f"top{rank}_return", available[hit], 1)
                same_episode = not online and source == query.source
                self_hits += same_episode
                target_hits += same_episode and agent == query.agent
                ep = self.online[source][0] if online else self.load_offline(source)
                if observer is not None:
                    if t >= ep.length or agent >= ep.alive.shape[1] or not ep.alive[t, agent]:
                        raise ValueError(f"Invalid source {source}, agent {agent} in {self.path} at t={t}")
                    observer.context(online, source, agent, ep)
                entries.append((ep, agent))
            metrics.add(prefix + "distinct_original_episodes", len(original_episodes), 1)
            if query.source >= 0:
                metrics.add(prefix + "self_episode_hits", self_hits)
                metrics.add(prefix + "self_episode_query_ratio", self_hits > 0, 1)
                metrics.add(prefix + "self_supervised_action_hits", target_hits)
                metrics.add(prefix + "self_supervised_action_query_ratio", target_hits > 0, 1)
                metrics.add(prefix + "self_supervised_action_slot_ratio", target_hits, len(hits))
                metrics.add("self_supervised_action_hits", target_hits)
                metrics.add("self_supervised_action_query_ratio", target_hits > 0, 1)
                metrics.add("self_episode_query_ratio", self_hits > 0, 1)
            if query.source >= 0:
                order_rng = rng if query.order_seed is None else np.random.default_rng(query.order_seed)
                order = order_rng.permutation(len(entries))
                entries = [entries[i] for i in order]
            all_contexts.append(entries)
        if latency:
            latency.add("faiss_retrieval", sum(latency.samples["faiss_query"][faiss_start:]))
        return all_contexts

    @lru_cache(maxsize=64)
    def load_offline(self, source):
        return self.records.load(source)


def decision_batch(queries, contexts, config, device, evaluation=False, no_context=False):
    """Compact context padding while preserving the original token positions."""
    k, limit = config["k"], config["episode_limit"]
    lengths = [0 if no_context else max((row[i][0].length for row in contexts if len(row) > i), default=0)
               for i in range(k)]
    starts = np.r_[0, np.cumsum(lengths)]
    query_width = max(q.t + 1 for q in queries)
    size, length = len(queries), int(starts[-1]) + query_width
    obs = np.zeros((size, length, queries[0].trajectory.obs.shape[-1]), dtype=np.float32)
    actions = np.zeros((size, length), dtype=np.int64)
    post = np.zeros((size, length, 3), dtype=np.float32)
    valid = np.zeros((size, length), dtype=bool)
    rtg = np.zeros((size, length, 1), dtype=np.float32)
    target = np.empty(size, dtype=np.int64)
    positions = np.concatenate([i * limit + np.arange(lengths[i]) for i in range(k)]
                               + [k * limit + np.arange(query_width)])

    def write(i, start, ep, agent, stop, query=False):
        slc = slice(start, start + stop)
        obs[i, slc] = ep.obs[:stop, agent]
        actions[i, slc] = ep.actions[:stop, agent]
        rewards = ep.rewards[:stop]
        valid[i, slc] = ep.alive[:stop, agent]
        cumulative = rewards.cumsum()
        reward_before = np.r_[0, cumulative[:-1]]
        online_query = query and evaluation
        initial = config["max_return"] if online_query else ep.rewards.sum()
        rtg[i, slc, 0] = initial - reward_before
        completion = ((initial - cumulative) < 0.01 if online_query
                      else cumulative > config["max_return"] - 0.1)
        post[i, slc, 0] = rewards
        post[i, slc, 1] = ep.terminated[:stop]
        post[i, slc, 2] = completion
        if online_query:
            # The live query has not executed its final (current) action.
            post[i, start + stop - 1] = 0

    for i, (q, row) in enumerate(zip(queries, contexts)):
        if not no_context:
            for j, (ep, agent) in enumerate(row):
                write(i, int(starts[j]), ep, agent, ep.length)
        write(i, int(starts[-1]), q.trajectory, q.agent, q.t + 1, query=True)
        target[i] = starts[-1] + q.t

    args = tuple(th.from_numpy(x).to(device) for x in (obs, actions, post, valid, positions, target, rtg))
    return args, length * 4, valid.sum(axis=1) * 4


@th.no_grad()
def retrieval_preflight(model, memory, config):
    """Measure unfiltered training retrieval on a fixed sample of real records."""
    from .metrics import Metrics

    rng = np.random.default_rng(config["seed"])
    size = min(config["retrieval_preflight_episodes"], len(memory.records.episodes))
    ids = rng.choice(len(memory.records.episodes), size, replace=False)
    metrics = Metrics()
    device = memory.device
    devices = [device.index] if device.type == "cuda" else []
    model.train()
    with th.random.fork_rng(devices=devices):
        th.manual_seed(config["seed"])
        for source in ids:
            ep = memory.records.load(int(source))
            keys, _ = memory.encode_episodes(model, [ep])
            queries, embeddings = [], []
            for agent in range(ep.alive.shape[1]):
                t = int(rng.choice(np.flatnonzero(ep.alive[:, agent])))
                queries.append(Query(ep, agent, t, int(source)))
                embeddings.append(keys[0, t, agent])
            memory.retrieve(queries, embeddings, metrics, rng=rng, exclude_self=False)
    model.eval()
    return {"episodes": size, "seed": config["seed"], "metrics": metrics.scalars()}
