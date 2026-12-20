"""Discover TABX HDF5 v2 shards and index episodes without loading observations."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, validate_reward_identity


H5_SCHEMA = (10, 378, 8)
H5_UNIT_SLOTS = 20
H5_TIMEOUT = 2


@dataclass(frozen=True)
class H5Shard:
    path: Path
    size: int
    sha256: str
    metadata: dict

    @property
    def identity(self):
        return tuple(str(self.metadata[field]) for field in ("task_id", "tier", "checkpoint_hash"))


@dataclass(frozen=True)
class H5Episode:
    frame_start: int
    step_start: int
    source_length: int
    end_reason: int
    seed: int


@dataclass(frozen=True)
class VerifiedH5Shard:
    sha256: str
    size: int
    state: tuple[int, int, int, int, int]

    def matches(self, shard):
        return (self.sha256 == shard.sha256 and self.size == shard.size
                and self.state == file_state(shard.path))


def file_digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def file_state(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_h5_shard(shard):
    state = file_state(shard.path)
    if state[2] != shard.size:
        raise ValueError(f"HDF5 shard size does not match its manifest: {shard.path}")
    actual = file_digest(shard.path)
    if actual != shard.sha256:
        raise ValueError(
            f"HDF5 SHA-256 mismatch for {shard.path} (manifest={shard.sha256}, actual={actual})"
        )
    if file_state(shard.path) != state:
        raise ValueError(f"HDF5 shard changed during SHA-256 verification: {shard.path}")
    return VerifiedH5Shard(actual, shard.size, state)


def discover_h5_shards(root):
    """Return the HDF5 files registered in collection manifests below root."""
    shards = {}
    for manifest in sorted(Path(root).rglob("manifest.json")):
        collection = json.loads(manifest.read_text())
        if not isinstance(collection, dict) or not isinstance(collection.get("shards"), list):
            continue
        for entry in collection["shards"]:
            filename = entry.get("path") if isinstance(entry, dict) else None
            if not isinstance(filename, str) or Path(filename).suffix != ".h5":
                continue
            path = (manifest.parent / filename).resolve()
            size, sha = entry.get("bytes"), entry.get("sha256")
            if (type(size) is not int or size <= 0 or not isinstance(sha, str) or len(sha) != 64
                    or any(ch not in "0123456789abcdefABCDEF" for ch in sha)):
                raise ValueError(f"Invalid HDF5 size or SHA-256 in {manifest}: {path}")
            metadata = collection.get("metadata")
            if (not isinstance(metadata, dict) or type(metadata.get("task_id")) not in (int, str)
                    or not str(metadata["task_id"]).strip()
                    or any(not isinstance(metadata.get(field), str) or not metadata[field].strip()
                           for field in ("tier", "checkpoint_hash"))):
                raise ValueError(f"Missing HDF5 collection identity in {manifest}")
            shard = H5Shard(path, size, sha.lower(), metadata)
            if shards.setdefault(path, shard) != shard:
                raise ValueError(f"Conflicting HDF5 manifest entries for {path}")
    return list(shards.values())


def discover_h5_inputs(roots):
    """Merge manifests from possibly overlapping input directories."""
    shards = {}
    for root in sorted({Path(path).resolve() for path in roots}):
        if not root.is_dir():
            raise ValueError(f"Record directory does not exist: {root}")
        for shard in discover_h5_shards(root):
            if shards.setdefault(shard.path, shard) != shard:
                raise ValueError(f"Conflicting HDF5 manifest entries for {shard.path}")
    return shards


def check_reward_metadata(shard, metadata):
    tagged = "reward_relabel" in shard.metadata
    if tagged != ("reward_relabel" in metadata):
        raise ValueError(f"{shard.path}: reward_relabel present on only one of HDF5 and manifest")
    if not tagged:
        return LEGACY
    identity = validate_reward_identity(shard.metadata["reward_relabel"], source=f"{shard.path} manifest")
    validate_reward_identity(metadata["reward_relabel"], identity["mode"], source=f"{shard.path} HDF5")
    if identity["mode"] == POSITIVE_ALIVE:
        for key in ("task_id", "tier", "checkpoint_hash", "bank_hash", "layout_version"):
            if metadata.get(key) != shard.metadata.get(key):
                raise ValueError(f"{shard.path}: HDF5 and manifest disagree on {key}")
        if metadata.get("layout_version") != "tabx-entity-slots-v2":
            raise ValueError(f"{shard.path}: positive_alive_v1 requires layout_version tabx-entity-slots-v2")
    return identity["mode"]


def scan_h5_shard(shard, limit):
    """Yield episode offsets and active ally masks. Only legacy records may be capped."""
    import h5py

    path = shard.path
    if path.stat().st_size != shard.size:
        raise ValueError(f"HDF5 shard size does not match its manifest: {path}")
    with h5py.File(path, "r") as data:
        if data.attrs.get("schema_version") != "tabx-hdf5-2":
            raise ValueError(f"Expected tabx-hdf5-2 in {path}")
        metadata = json.loads(data.attrs.get("metadata", "{}"))
        if (not isinstance(metadata, dict) or
                any(field in metadata and str(metadata[field]) != str(shard.metadata[field])
                    for field in ("task_id", "tier", "checkpoint_hash"))):
            raise ValueError(f"HDF5 collection identity does not match its manifest: {path}")
        reward_mode = check_reward_metadata(shard, metadata)

        def dataset(name, shape, dtype):
            value = data.get(name)
            if not isinstance(value, h5py.Dataset) or value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid HDF5 dataset {name} in {path} (expected shape {shape}, dtype {dtype})")
            return value

        lengths = data.get("episodes/length")
        if not isinstance(lengths, h5py.Dataset) or lengths.ndim != 1 or lengths.dtype != np.dtype("int64"):
            raise ValueError(f"Invalid HDF5 episode lengths in {path}")
        lengths = lengths[:]
        n = len(lengths)
        frames = dataset("episodes/frame_offsets", (n + 1,), "int64")[:]
        steps = dataset("episodes/step_offsets", (n + 1,), "int64")[:]
        if (not n or np.any(lengths <= 0) or frames[0] != 0 or steps[0] != 0
                or not np.array_equal(np.diff(frames), lengths + 1)
                or not np.array_equal(np.diff(steps), lengths)):
            raise ValueError(f"Invalid HDF5 frame/step offsets in {path}")

        seeds = dataset("episodes/seed", (n,), "int64")[:]
        if reward_mode == POSITIVE_ALIVE:
            capped = np.flatnonzero(lengths > limit)
            if capped.size:
                i = capped[0]
                raise ValueError(
                    f"{path}: {reward_mode} does not allow truncated episodes. "
                    f"seed={seeds[i]}, source_length={lengths[i]}, episode_limit={limit}, "
                    f"capped_episodes={capped.size}"
                )
        reasons = dataset("episodes/end_reason", (n,), "uint8")[:]
        if not np.isin(reasons, (1, H5_TIMEOUT, 3)).all():
            raise ValueError(f"Invalid HDF5 end reason in {path}")

        allies, obs_size, actions = H5_SCHEMA
        n_frames, n_steps = int(frames[-1]), int(steps[-1])
        dataset("frames/obs", (n_frames, allies, obs_size), "float32")
        dataset("transitions/actions", (n_steps, allies, 1), "int64")
        dataset("transitions/reward", (n_steps, 1), "float32")
        dataset("transitions/terminated", (n_steps, 1), "uint8")
        if "frames/avail_actions" in data:
            dataset("frames/avail_actions", (n_frames, allies, actions), "uint8")
        if "frames/state" in data:
            dataset("frames/state", (n_frames, 340), "float32")
        for group, size in (("frames", n_frames), ("transitions", n_steps)):
            for name, value in data[group].items():
                if not isinstance(value, h5py.Dataset) or not value.ndim or len(value) != size:
                    raise ValueError(f"Invalid HDF5 offset endpoint for {group}/{name} in {path}")

        alive = dataset("frames/alive", (n_frames, allies), "uint8")[:]
        present = dataset("frames/present", (n_frames, allies), "uint8")[:]
        if (alive > 1).any() or (present > 1).any():
            raise ValueError(f"Expected binary HDF5 alive and present masks in {path}")
        active = (alive & present).astype(bool)
        for frame, step, length, reason, seed in zip(frames, steps, lengths, reasons, seeds):
            span = H5Episode(int(frame), int(step), int(length), int(reason), int(seed))
            yield span, active[frame:frame + min(length, limit)]


def read_h5_observations(data, span, length, columns):
    frames = slice(span.frame_start, span.frame_start + length)
    obs = data["frames/obs"][frames][:, columns]
    alive = data["frames/alive"][frames][:, columns].astype(bool)
    alive &= data["frames/present"][frames][:, columns].astype(bool)
    return obs, alive, H5_UNIT_SLOTS
