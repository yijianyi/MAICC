"""Read TABX NPY records and HDF5 shards as complete, capped episodes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch as th

from src.tabx_reward.spec import LEGACY, reward_identity, validate_reward_identity

from .h5_records import (
    H5_SCHEMA, H5_TIMEOUT, H5Episode, discover_h5_inputs, read_h5_observations, scan_h5_shard,
    verify_h5_shard,
)


BUCKETS = ("1-128", "129-256", "257-384", "385-512")
ARRAYS = ("obs_flat", "actions_behavior", "actions_reference", "reward_team",
          "unit_is_alive", "unit_team", "done", "truncation", "reset", "episode_id")


def buckets(length):
    return np.minimum((np.asarray(length) - 1) // 128, len(BUCKETS) - 1)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=64)
def array(path, name):
    return np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class Episode:
    key: str
    task: str
    path: Path
    start: int
    stop: int
    columns: tuple
    length: int
    h5: H5Episode | None = None


@dataclass
class Trajectory:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    alive: np.ndarray
    slots: tuple | None = None
    dt_targets: np.ndarray | None = None

    @property
    def labels(self):
        return self.actions if self.dt_targets is None else self.dt_targets

    @property
    def length(self):
        return len(self.rewards)


class Records:
    def __init__(self, roots, episode_limit, action_labels, *, schema=None, verified_h5=None):
        self._initialize(episode_limit, action_labels, schema)
        inputs = sorted({Path(path).resolve() for path in roots})
        shards = discover_h5_inputs(inputs)
        if shards and self.teacher:
            raise ValueError("HDF5 input in this loader has no reference action labels. Use --action-labels behavior.")
        paths = {p.parent.resolve() for root in inputs for p in root.rglob("obs_flat.npy")}
        self.reward_identity = reward_identity(LEGACY) if paths else None
        self.bank_hashes = set()
        if paths:
            for shard in shards.values():
                if "reward_relabel" in shard.metadata:
                    validate_reward_identity(shard.metadata["reward_relabel"], LEGACY,
                                             source=f"NPY mixed with {shard.path}")
        for path in sorted(paths):
            self._read_record(path, episode_limit)
        verified_h5 = verified_h5 or {}
        for path in sorted(shards):
            self._read_h5_shard(shards[path], episode_limit, verified_h5.get(path))
        self.finalize_episode_order(roots)
        version_data = {**self.metadata, "episode_limit": episode_limit,
                        "records": {key: {k: v for k, v in record.items() if k != "path"}
                                    for key, record in self.records.items()}}
        self.version = digest(version_data)
        self.encoder_version = digest({**version_data, "records": {
            key: {**record, "files": {k: v for k, v in record["files"].items() if k != "actions_reference"}}
            for key, record in version_data["records"].items()}})
        # Scanning a large split should leave no cached file descriptors behind.
        array.cache_clear()

    def _initialize(self, episode_limit, action_labels, schema):
        self.episodes = []
        self.episode_keys = set()
        self.records = {}
        self.counts = Counter()
        self.transitions = np.zeros(4, dtype=np.int64)
        self.actions = np.zeros(4, dtype=np.int64)
        self.steps = np.zeros(episode_limit, dtype=np.int64)
        self.teacher = action_labels == "reference"
        self.observation_scale = None
        self.schema = schema

    def finalize_episode_order(self, roots):
        self.episodes.sort(key=lambda episode: episode.key)
        if not self.episodes:
            raise ValueError(f"No complete TABX episodes in {roots}")
        self.by_task = defaultdict(list)
        for i, ep in enumerate(self.episodes):
            self.by_task[ep.task].append(i)
        self.metadata = {
            "episodes_per_task": {task: len(ids) for task, ids in self.by_task.items()},
            "records": self.records,
            "episodes": [episode.key for episode in self.episodes],
            "counts": dict(self.counts),
            "buckets": {
                name: {"transitions": int(self.transitions[i]), "actions": int(self.actions[i])}
                for i, name in enumerate(BUCKETS)
            },
        }

    def _check_schema(self, path, shape):
        if self.schema is not None and self.schema != shape:
            raise ValueError(f"Incompatible TABX schema {shape} at {path}, expected {self.schema}")
        self.schema = shape

    def _register_episode(self, key, task, path, start, alive, *, capped, h5=None):
        columns = tuple(np.flatnonzero(alive.any(axis=0)))
        if not columns:
            self.counts["no_active_allies"] += 1
            return
        if key in self.episode_keys:
            raise ValueError(f"Duplicate original episode {key}")
        self.episode_keys.add(key)
        length = len(alive)
        self.episodes.append(Episode(key, task, path, start, start + length, columns, length, h5))
        time_buckets = buckets(np.arange(1, length + 1))
        action_counts = alive.sum(axis=1)
        np.add.at(self.transitions, time_buckets, 1)
        np.add.at(self.actions, time_buckets, action_counts)
        self.steps[:length] += action_counts
        self.counts["included"] += 1
        self.counts["capped"] += int(capped)

    def _read_h5_shard(self, shard, limit, verification):
        if verification is None or not verification.matches(shard):
            verify_h5_shard(shard)
        task, tier, checkpoint_hash = shard.identity
        collection = f"h5/{task}/{tier}/{checkpoint_hash}"
        key = f"{collection}/{shard.sha256}"
        if key in self.records:
            raise ValueError(f"Duplicate original HDF5 shard {key}")
        self._check_schema(shard.path, H5_SCHEMA)
        self.records[key] = {
            "path": str(shard.path),
            "schema": H5_SCHEMA,
            "format": "tabx-hdf5-2",
            "metadata_sha256": digest(shard.metadata),
            "files": {"shard": {"bytes": shard.size, "sha256": shard.sha256}},
        }
        for span, alive in scan_h5_shard(shard, limit):
            self._register_episode(f"{collection}/seed-{span.seed}", task, shard.path, span.step_start, alive,
                                   capped=len(alive) < span.source_length, h5=span)
        identity = shard.metadata.get("reward_relabel") or reward_identity(LEGACY)
        if self.reward_identity is not None and identity != self.reward_identity:
            validate_reward_identity(identity, self.reward_identity["mode"],
                                     source=f"Mixed TABX rewards at {shard.path}")
        self.reward_identity = identity
        if identity["mode"] != LEGACY:
            self.bank_hashes.add(shard.metadata.get("bank_hash"))

    def _read_record(self, path, limit, *, versioned=True):
        meta = json.loads((path / "meta.json").read_text())
        task = str(meta["task_id"])
        key = f"{task}/record-{meta['record_id']}/seed-{meta.get('seed')}"
        if key in self.records:
            raise ValueError(f"Duplicate original record {key}")
        n_agents, obs_dim = array(path, "obs_flat").shape[1:]
        n_actions = int(meta["action_dim"])
        shape = (n_agents, obs_dim, n_actions)
        self._check_schema(path, shape)
        names = set(ARRAYS) - (set() if self.teacher else {"actions_reference"})
        files = {name: path / f"{name}.npy" for name in sorted(names)}
        self.records[key] = {
            "path": str(path),
            "schema": shape,
            "physics": meta.get("physics"),
            **({"metadata_sha256": digest(meta)} if versioned else {}),
            "seed": meta.get("seed"),
            "files": {name: [file.stat().st_size, file.stat().st_mtime_ns] for name, file in files.items()},
        }
        allies = tuple(meta["unit_keys"].index(unit) for unit in meta["ally_keys"])
        reset = array(path, "reset").reshape(-1).astype(bool)
        ids = array(path, "episode_id").reshape(-1)
        done = array(path, "done").reshape(-1).astype(bool)
        timeout = array(path, "truncation").reshape(-1).astype(bool)
        boundaries = np.flatnonzero(reset | np.r_[True, ids[1:] != ids[:-1]])
        for start, end in zip(boundaries, np.r_[boundaries[1:], len(ids)]):
            if not reset[start]:
                self.counts["missing_reset"] += 1
                continue
            endings = np.flatnonzero((done | timeout)[start:end])
            if not len(endings) and end - start < limit:
                self.counts["incomplete"] += 1
                continue
            end = int(start + endings[0] + 1) if len(endings) else int(end)
            stop = min(int(start) + limit, end)
            alive = array(path, "unit_is_alive")[start:stop, allies].astype(bool)
            alive &= array(path, "unit_team")[start:stop, allies] == 0
            capped = stop < end or (not len(endings) and len(alive) == limit)
            self._register_episode(f"{key}#{int(ids[start])}@{start}", task, path, int(start), alive, capped=capped)

    def read_observations(self, episode):
        """Return unnormalized observations, active slots and the full unit-slot count."""
        if episode.h5 is not None:
            import h5py

            with h5py.File(episode.path, "r") as data:
                return read_h5_observations(data, episode.h5, episode.length, episode.columns)

        slc = slice(episode.start, episode.stop)
        path = episode.path
        meta = record_meta(path)
        allies = tuple(meta["unit_keys"].index(meta["ally_keys"][slot]) for slot in episode.columns)
        obs = np.array(array(path, "obs_flat")[slc][:, episode.columns], dtype=np.float32)
        alive = array(path, "unit_is_alive")[slc, allies].astype(bool)
        alive &= array(path, "unit_team")[slc, allies] == 0
        return obs, alive, len(meta["unit_keys"])

    def _load_h5(self, episode):
        import h5py

        span = episode.h5
        steps = slice(episode.start, episode.stop)
        with h5py.File(episode.path, "r") as data:
            obs, alive, _ = read_h5_observations(data, span, episode.length, episode.columns)
            actions = data["transitions/actions"][steps, :, 0][:, episode.columns].astype(np.int64)
            rewards = data["transitions/reward"][steps, 0].astype(np.float32)
            done = bool(data["transitions/terminated"][episode.stop - 1, 0])
        terminal = episode.length == span.source_length and done and span.end_reason != H5_TIMEOUT
        return obs, actions, rewards, terminal, alive

    def load(self, i):
        ep = self.episodes[i]
        targets = None
        if ep.h5 is not None:
            obs, actions, rewards, terminal, alive = self._load_h5(ep)
            if not np.isfinite(rewards).all():
                raise ValueError(f"Expected finite team reward in {ep.key}")
        else:
            obs, alive, _ = self.read_observations(ep)
            slc = slice(ep.start, ep.stop)
            path = ep.path
            actions = np.array(array(path, "actions_behavior")[slc][:, ep.columns], dtype=np.int64)
            if self.teacher:
                targets = np.array(array(path, "actions_reference")[slc][:, ep.columns], dtype=np.int64)
            team = array(path, "reward_team")[slc].reshape(ep.length, -1)
            rewards = np.array(team[:, 0], dtype=np.float32)
            if not np.isfinite(rewards).all() or not np.allclose(team, rewards[:, None], atol=1e-6):
                raise ValueError(f"Expected shared finite team-0 reward in {ep.key}")
            terminal = bool(array(path, "done")[ep.stop - 1]) and not bool(array(path, "truncation")[ep.stop - 1])

        for name, values in (("actions_behavior", actions), ("actions_reference", targets)):
            if values is not None:
                if np.any((values[alive] < 0) | (values[alive] >= self.schema[2])):
                    raise ValueError(f"{name} out of range in {ep.key}")
                values[~alive] = 0
        preprocess_obs(obs, self.observation_scale)
        terminated = np.zeros(ep.length, dtype=bool)
        terminated[-1] = terminal
        return Trajectory(obs, actions, rewards, terminated, alive, ep.columns, targets)


@lru_cache(maxsize=64)
def record_meta(path):
    return json.loads((path / "meta.json").read_text())


def collate(episodes, device):
    """Pad to this microbatch's maximum length and number of ally slots."""
    length = max(ep.length for ep in episodes)
    agents = max(ep.obs.shape[1] for ep in episodes)
    size, features = len(episodes), episodes[0].obs.shape[-1]
    obs = np.zeros((size, length, agents, features), dtype=np.float32)
    actions = np.zeros((size, length, agents), dtype=np.int64)
    rewards = np.zeros((size, length), dtype=np.float32)
    terminated = np.zeros((size, length), dtype=bool)
    transition = np.zeros((size, length), dtype=bool)
    alive = np.zeros((size, length, agents), dtype=bool)
    for i, ep in enumerate(episodes):
        t, n = ep.actions.shape
        obs[i, :t, :n] = ep.obs
        actions[i, :t, :n] = ep.actions
        rewards[i, :t] = ep.rewards
        terminated[i, :t] = ep.terminated
        transition[i, :t] = True
        alive[i, :t, :n] = ep.alive
    return tuple(th.from_numpy(x).to(device) for x in (obs, actions, rewards, terminated, transition, alive))


def trajectory_features(rewards, terminated, max_return):
    cumulative = rewards.cumsum(dim=-1)
    rtg = rewards.sum(dim=-1, keepdim=True) - cumulative + rewards
    post = th.stack((rewards, terminated, cumulative > max_return - 0.1), dim=-1)
    return rtg.unsqueeze(-1), post


def preprocess_obs(obs, scaling):
    np.nan_to_num(obs, copy=False, nan=0, posinf=0, neginf=0)
    if scaling is not None:
        obs /= np.asarray(scaling["scale"], dtype=np.float32)
    return obs


def observation_layout(n_units, obs_dim):
    own = ("health", "max_health", "absolute_x", "absolute_y", None, "attack_range",
           "attack_damage", "cooldown", None, "body_radius", "body_weight", "sight_angle", None, "speed")
    other = ("health", "max_health", "relative_x", "relative_y", None, "attack_range",
             "attack_damage", "cooldown", None, "body_radius", "body_weight", "sight_angle",
             None, None, None, "speed")
    zone = (None, "zone_relative_x", "zone_relative_y", "zone_axis_x", "zone_axis_y", "zone_effect")
    n_zones, remainder = divmod(obs_dim - len(own) - (n_units - 1) * len(other), len(zone))
    if n_zones < 0 or remainder:
        raise ValueError(f"Expected TABX flat observations for {n_units} units, got {obs_dim} features")
    return own + other * (n_units - 1) + zone * n_zones


def fit_observation_scale(records):
    """Share max-absolute scales across repeated instances of each continuous field."""
    fields = None
    scale = np.zeros(records.schema[1], dtype=np.float32)
    for episode in records.episodes:
        obs, alive, n_units = records.read_observations(episode)
        layout = observation_layout(n_units, obs.shape[-1])
        if fields is not None and fields != layout:
            raise ValueError("Training records use multiple TABX observation field layouts")
        fields = layout
        raw = obs[alive]
        preprocess_obs(raw, None)
        np.maximum(scale, np.abs(raw).max(axis=0), out=scale)
    by_field = {}
    for field, value in zip(fields, scale):
        if field is not None:
            by_field[field] = max(by_field.get(field, 0), float(value))
    return {"method": "train_live_max_abs", "fields": list(fields),
            "scale": [by_field.get(field, 0) or 1.0 for field in fields]}
