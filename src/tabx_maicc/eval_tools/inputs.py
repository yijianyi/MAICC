"""Read training artifacts without deriving training versions or modifying inputs."""

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, resolve_spec

from ..data import Records, array, observation_layout
from ..h5_records import H5_SCHEMA, H5Shard, scan_h5_shard
from ..memory import Memory
from .protocol import read
from .report import reward_mode


def training_revision(training, state):
    found = {}
    for label, record in (("run", training), ("checkpoint", state)):
        for path in ("reward_audit.maicc_commit", "git_commit", "maicc_commit"):
            value = record
            for key in path.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, str) and value.strip():
                found[f"{label}.{path}"] = value.strip()
    key = next(iter(found), None)
    return {
        "training_commit": found.get(key),
        "training_commit_source": key,
        "training_commit_conflict": len(set(found.values())) > 1,
        "training_commit_candidates": found,
    }


def read_eval_checkpoint(path, load):
    state = load(path)
    if state.get("semantics_version") != 2 or state.get("stage") != "dt":
        raise ValueError("Evaluation requires a semantics v2 DT checkpoint")
    config = state["config"]
    mode = reward_mode(state, source=path)
    labels = state["action_labels"]
    if labels not in ("behavior", "reference") or not 0 < config["episode_limit"] <= 512:
        raise ValueError("Invalid action labels or episode limit")
    if mode == POSITIVE_ALIVE and (
        state.get("tabx_reward", {}).get("mode") != mode
        or config.get("tabx_reward_mode") != mode
        or labels != "behavior"
        or state.get("reward", {}).get("mode") != "shared_team_0"
        or any(config[k] != resolve_spec(mode)[k] for k in ("min_return", "max_return"))
    ):
        raise ValueError("Positive reward requires shared_team_0 behavior with return range [0,2]")
    run = path.parents[2] if path.parent.name == "checkpoints" and path.parent.parent.name == "dt" else None
    meta = read(run / "run.json") if run and (run / "run.json").exists() else {}
    if meta:
        reward_mode(meta, mode, source=run / "run.json")
        if meta.get("action_labels", labels) != labels or (
            mode == POSITIVE_ALIVE and meta.get("reward", {}).get("mode") != "shared_team_0"
        ):
            raise ValueError("Training run labels or reward mismatch")
    scale = config.get("observation_scaling")
    if scale is not None:
        values = np.asarray(scale["scale"])
        if (
            values.shape != (378,)
            or not np.isfinite(values).all()
            or (values <= 0).any()
            or scale["fields"] != list(observation_layout(20, 378))
        ):
            raise ValueError("Invalid observation scaling")
    elif config.get("normalize_observations"):
        raise ValueError("Missing observation scaling")
    return state, mode, run, meta


class EvalRecords(Records):
    def __init__(self, roots, config, labels, mode):
        limit = config["episode_limit"]
        self._initialize(limit, labels, H5_SCHEMA)
        self.observation_scale = config.get("observation_scaling")
        self.mode = mode
        shards = {}
        paths = set()
        for root in sorted({Path(p).resolve() for p in roots}):
            if not root.is_dir():
                raise ValueError(f"Missing records: {root}")
            paths.update(p.parent.resolve() for p in root.rglob("obs_flat.npy"))
            for path in sorted(root.rglob("manifest.json")):
                collection = read(path)
                if not isinstance(collection, dict):
                    continue
                for item in collection.get("shards", []):
                    if not isinstance(item, dict) or not str(item.get("path")).endswith(".h5"):
                        continue
                    file = (path.parent / item["path"]).resolve()
                    metadata = collection["metadata"]
                    fields = ("task_id", "tier", "checkpoint_hash")
                    if not all(
                        str(metadata.get(k, "")).strip() and metadata.get(k) is not None for k in fields
                    ):
                        raise ValueError(f"Missing collection identity: {path}")
                    actual = file.stat().st_size
                    if item.get("bytes", actual) != actual:
                        raise ValueError(f"Invalid shard size: {file}")
                    shard = H5Shard(file, actual, "", metadata)
                    previous = shards.setdefault(file, shard)
                    if previous.identity != shard.identity or previous.metadata.get(
                        "layout_version"
                    ) != metadata.get("layout_version"):
                        raise ValueError(f"Conflicting shard {file}")
                    reward_mode(metadata, mode, "reward_relabel", source=path)
        if paths and mode != LEGACY or shards and self.teacher:
            raise ValueError("Incompatible labels or reward for record format")
        for path in sorted(paths):
            self._read_record(path, limit, versioned=False)
        for path, shard in sorted(shards.items()):
            task, tier, coach = shard.identity
            self.records[str(path)] = {"path": str(path), "bytes": shard.size}
            for span, alive in scan_h5_shard(shard, limit, check_metadata=self.check_metadata):
                if not 0 <= span.seed < 2**32:
                    raise ValueError(f"Invalid seed {span.seed} in {path}")
                self._register_episode(
                    f"h5/{task}/{tier}/{coach}/seed-{span.seed}",
                    task,
                    path,
                    span.step_start,
                    alive,
                    capped=len(alive) < span.source_length,
                    h5=span,
                )
        self.finalize_episode_order(roots)
        array.cache_clear()

    def check_metadata(self, shard, metadata):
        reward_mode(metadata, self.mode, "reward_relabel", source=shard.path)
        if any(
            str(metadata.get(k)) != str(shard.metadata.get(k))
            for k in ("task_id", "tier", "checkpoint_hash", "layout_version")
        ):
            raise ValueError(f"Shard identity or layout mismatch: {shard.path}")
        if self.mode == POSITIVE_ALIVE and metadata.get("layout_version") != "tabx-entity-slots-v2":
            raise ValueError(f"Invalid positive reward layout: {shard.path}")
        return self.mode


class EvalMemory(Memory):
    def __init__(self, records, config, device, root, version, cache):
        self.records, self.config, self.device = records, config, device
        self.width = config["n_embd"]
        self.path = cache.resolve()
        self.index_source = "cache"
        self.online = []
        self.build_seconds = 0.0
        # Scope caches to this run. Task views share these bound callables.
        self.offline_index = lru_cache(maxsize=24)(self._open_step)
        self.load_offline = lru_cache(maxsize=64)(records.load)
        if version:
            if (
                not isinstance(version, str)
                or version in (".", "..")
                or Path(version).name != version
                or "\\" in version
            ):
                raise ValueError("Expected single index directory name")
            path = Path(root) / f"width-{self.width}" / version
            if path.exists():
                self.path = path.resolve()
                self.index_source = "training"

    def open(self):
        super().open()
        n = len(self.records.episodes)
        m = int(self.records.steps.sum())
        for name, shape, dtype in (
            ("keys", (m, self.width), "float32"),
            ("sources", (m, 2), "int32"),
            ("offsets", (len(self.records.steps) + 1,), "int64"),
            ("returns", (n,), "float32"),
        ):
            value = getattr(self, name)
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid {self.path}/{name}.npy, expected {shape} {dtype}")
        if self.offsets[0] != 0 or self.offsets[-1] != m or not np.isfinite(self.returns).all():
            raise ValueError(f"Invalid offsets or returns in {self.path}")
        self.lengths = np.array([e.length for e in self.records.episodes])
        self.widths = np.array([len(e.columns) for e in self.records.episodes])

    def _open_step(self, t):
        a, b = self.offsets[t : t + 2]
        sources = self.sources[a:b]
        ids, agents = sources.T
        if (
            (sources < 0).any()
            or (ids >= len(self.lengths)).any()
            or (self.lengths[ids] <= t).any()
            or (agents >= self.widths[ids]).any()
        ):
            raise ValueError(f"Invalid {self.path}/sources.npy at t={t}")
        start = perf_counter()
        index = self._index(self.keys[a:b])
        self.build_seconds += perf_counter() - start
        return index, sources
