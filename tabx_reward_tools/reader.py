"""Validate collection manifests and reconstruct post-reset TABX health from v2 data."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from src.tabx_maicc.h5_records import H5Shard, file_digest, scan_h5_shard, verify_h5_shard


LIMIT = 512
IDLE_ACTION = 7
TEAMS = np.repeat(np.arange(2, dtype=np.int32), 10)
TOLERANCE = 2e-6
PHYSICS = Path(__file__).resolve().parents[1] / "TABX/src/tabx/physics/parameters/default.json"


@dataclass(frozen=True)
class Source:
    split: str
    relative: Path
    index: int
    shard: H5Shard

    @property
    def collection(self):
        return "h5/" + "/".join(self.shard.identity)


@dataclass
class Episode:
    seed: int
    hp: np.ndarray
    alive: np.ndarray
    present: np.ndarray
    win: bool
    winner: int
    timeout: bool
    old_rewards: np.ndarray
    old_step_error: float
    final_hp_error: float
    old_return_error: float

    @property
    def length(self):
        return len(self.old_rewards)


def load_bank(path):
    if path is None:
        return None, {}
    digest = file_digest(path)
    bank = json.loads(path.read_text())
    if bank.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported task bank schema in {path}")
    tasks = {str(task["task_id"]): task for task in bank["tasks"]}
    if not tasks or len(tasks) != len(bank["tasks"]):
        raise ValueError(f"Missing or duplicate task_id in {path}")
    return digest, tasks


def discover(root, bank_hash, *, task=None, full=False):
    """Keep logical paths for split membership, resolved paths for read-only access."""
    if not root.is_dir():
        raise ValueError(f"Missing input directory {root}")
    if full and any(not (root / split).is_dir() for split in ("train", "val")):
        raise ValueError("A complete data-split with train and val is required")
    if any(root.rglob("obs_flat.npy")):
        raise ValueError(f"NPY records are not HDF5 v2 input: {root}")
    sources, seen, collections = [], set(), {}
    for path in sorted(root.rglob("manifest.json")):
        manifest = json.loads(path.read_text())
        meta = manifest["metadata"]
        task_id, tier = str(meta["task_id"]), meta["tier"]
        if task is not None and task_id != str(task):
            continue
        relative = path.parent.relative_to(root)
        split = relative.parts[0] if relative.parts and relative.parts[0] in ("train", "val") else root.name
        if full and (split not in ("train", "val") or relative.parts != (split, task_id, tier)):
            raise ValueError(f"Invalid split/task/tier in {path}")
        if (not task_id or tier not in ("half", "high") or not meta.get("checkpoint_hash")
                or not meta.get("bank_hash") or not manifest["shards"]):
            raise ValueError(f"Missing collection identity or shards in {path}")
        if "reward_relabel" in meta:
            raise ValueError(f"Already relabeled: {path}")
        if meta.get("layout_version") != "tabx-entity-slots-v2":
            raise ValueError(f"Expected layout_version tabx-entity-slots-v2 in {path}")
        if bank_hash is None:
            bank_hash = meta["bank_hash"]
        if meta["bank_hash"] != bank_hash:
            raise ValueError(f"bank_hash mismatch in {path}")
        if collections.setdefault((task_id, tier), meta) != meta:
            raise ValueError(f"Inconsistent collection metadata in {path}")
        for index, entry in enumerate(manifest["shards"]):
            name = Path(entry["path"])
            if name.name != entry["path"] or name.suffix != ".h5":
                raise ValueError(f"Invalid shard path in {path}: {name}")
            target = (path.parent / name).resolve(strict=True)
            stat = target.stat()
            inode = stat.st_dev, stat.st_ino
            if not target.is_file() or inode in seen:
                raise ValueError(f"Invalid or repeated input shard {target}")
            seen.add(inode)
            shard = H5Shard(target, entry["bytes"], entry["sha256"], meta)
            sources.append(Source(split, relative / name, index, shard))
    if not sources:
        raise ValueError(f"No TABX HDF5 shards for task {task or '*'} in {root}")
    if full:
        actual = {(s.split, *s.shard.identity[:2]) for s in sources}
        required = {(split, task_id, tier) for task_id, _ in collections
                    for split in ("train", "val") for tier in ("half", "high")}
        if actual != required:
            raise ValueError(f"Incomplete train/val collections: {sorted(required - actual)}")
    return sources


def check_storage(data):
    # Even a byte-for-byte HDF5 copy can refer to storage outside the copied file.
    for name in data:
        if not isinstance(data.get(name, getlink=True), h5py.HardLink) or not isinstance(data[name], h5py.Group):
            raise ValueError(f"Invalid HDF5 group {name}")
        group = data[name]
        for key in group:
            if not isinstance(group.get(key, getlink=True), h5py.HardLink):
                raise ValueError(f"Linked dataset {name}/{key}")
            value = group[key]
            if not isinstance(value, h5py.Dataset) or value.external or value.is_virtual:
                raise ValueError(f"Expected self-contained dataset {name}/{key}")


def reset_health(units, slots, meta, task, zone_state):
    """TABX caches parsed_state before applying reset lava. Use actual HP for the new mask."""
    observed = units[0, slots, 0]
    present = np.zeros(20, bool)
    present[slots] = True
    if task is None:
        if not np.all(units[0, slots, 1] == 1):
            raise ValueError("A task bank is required to verify non-full initial HP")
        # Without the bank accept only unambiguous, full-health starts outside lava.
        if np.count_nonzero(zone_state[:, 0]) != meta.get("n_zone", 0):
            raise ValueError("A task bank is required to verify initial zones")
        for zone in zone_state[zone_state[:, 0] == 1]:
            axes = zone[3:5]
            positions = units[0, slots, 2:4]
            if (axes <= 0).any() or ((((positions - zone[1:3]) / axes)**2).sum(1) <= 1.000001).any():
                raise ValueError("A task bank is required to verify initial lava damage")
        return present, observed, observed

    sc = task["scenario"]
    teams = np.asarray(sc["teams"]).reshape(-1)
    if not np.array_equal(teams, TEAMS[slots]):
        raise ValueError("unit_slots disagree with task bank teams")
    present[slots] &= ~np.asarray(sc["is_disabled"], bool).reshape(-1)
    maximum = np.asarray(sc["healths"], np.float32).reshape(-1)
    if not np.isfinite(maximum).all() or (maximum[present[slots]] <= 0).any():
        raise ValueError("Invalid task bank healths")
    reset = maximum.copy()
    zones = task["zone_scenario"]
    if int(zones["n_zone"]) != meta.get("n_zone", int(zones["n_zone"])):
        raise ValueError("n_zone does not match task bank")
    for i in range(int(zones["n_zone"])):
        if int(zones["zone_type"][i][0]) != 1:
            continue
        position = np.asarray(zones["position"][i], np.float32)
        axes = np.asarray(zones["axes"][i], np.float32)
        if np.any(axes <= 0):
            raise ValueError("Invalid lava axes")
        distance = ((units[0, slots, 2:4] - position) ** 2 / axes**2).sum(axis=1)
        if np.any(abs(distance - 1) < 1e-6):
            raise ValueError("Ambiguous initial lava boundary")
        inside = distance <= 1
        if inside.any():
            params = meta.get("official_tabx", {}).get("parameter_json_sha256", {})
            if params.get("src/tabx/physics/parameters/default.json") != file_digest(PHYSICS):
                raise ValueError("Unverified physics dt for initial lava damage")
            dt = np.float32(json.loads(PHYSICS.read_text())["dt"][0])
            effect = np.float32(zones["effect_value"][i][0])
            reset = np.clip(reset - inside * effect * dt, 0, maximum)
    if not (np.allclose(observed, maximum, atol=1e-5, rtol=1e-6)
            or np.allclose(observed, reset, atol=1e-5, rtol=1e-6)):
        raise ValueError("Unverified initial HP against task bank and reset zones")
    return present, maximum, reset


def validate_executed_actions(actions, avail_actions, alive, present):
    """Check all frame masks and match each executed action to its pre-action frame."""
    actions = np.asarray(actions)
    avail = np.asarray(avail_actions)
    alive = np.asarray(alive, dtype=bool)
    present = np.asarray(present, dtype=bool)
    if actions.ndim != 3 or actions.shape[1:] != (10, 1) or actions.dtype.kind not in "iu":
        raise ValueError("Expected integer executed actions with shape (T, 10, 1)")
    frame_shape = (len(actions) + 1, 10)
    if avail.shape != (*frame_shape, 8):
        raise ValueError("Invalid available action shape")
    if alive.shape != frame_shape or present.shape != frame_shape:
        raise ValueError("Invalid alive or present shape")
    if not np.isin(avail, (0, 1)).all():
        raise ValueError("Non-binary available actions")
    if (alive & ~present).any():
        raise ValueError("Placeholder unit cannot be alive")

    counts = avail.sum(axis=-1)
    if (counts == 0).any():
        raise ValueError("Empty legal action set")
    inactive = ~(alive & present)
    if (inactive & ((counts != 1) | (avail[..., IDLE_ACTION] != 1))).any():
        raise ValueError("Inactive units must allow only IDLE")

    executed = actions[..., 0]
    if ((executed < 0) | (executed >= avail.shape[-1])).any():
        raise ValueError("Executed action out of range")
    legal = np.take_along_axis(avail[:-1], actions, axis=-1)[..., 0]
    if not legal.all():
        t, agent = np.argwhere(legal == 0)[0]
        raise ValueError(f"Illegal executed action: step={t}, agent={agent}, action={executed[t, agent]}")


def read_episode(arrays, span, i, meta, slots, task):
    n = span.source_length
    frames = slice(span.frame_start, span.frame_start + n + 1)
    steps = slice(span.step_start, span.step_start + n)
    ep = arrays["episodes"]
    obs = arrays["frames"]["obs"][frames]
    state = arrays["frames"]["state"][frames]
    actions = arrays["transitions"]["actions"][steps]
    old = arrays["transitions"]["reward"][steps, 0]
    terminated = arrays["transitions"]["terminated"][steps, 0]
    if n > LIMIT or n > meta.get("episode_limit", LIMIT) or terminated[:-1].any() or terminated[-1] != 1:
        raise ValueError("Invalid length or terminated flags")
    win, winner = int(ep["is_win"][i]), int(ep["winner"][i])
    if winner not in (-1, 0, 1) or win != int(winner == 0):
        raise ValueError("Invalid is_win/winner labels")
    if "hit_time_limit" in ep and (ep["hit_time_limit"][i] not in (0, 1) or
                                   (span.end_reason == 2 and not ep["hit_time_limit"][i])):
        raise ValueError("Invalid hit_time_limit")
    for field, values in (("obs", obs), ("state", state), ("reward", old)):
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {field}")
    digest = sha256()
    for x in (obs, state, actions):
        digest.update(np.ascontiguousarray(x))
    if digest.hexdigest().encode() != ep["trajectory_hash"][i]:
        raise ValueError("trajectory_hash mismatch for obs/state/actions")
    validate_executed_actions(actions, arrays["frames"]["avail_actions"][frames],
                              arrays["frames"]["alive"][frames], arrays["frames"]["present"][frames])

    units = state[:, :280].reshape(n + 1, 20, 14)
    hp = units[:, :, 0].copy()
    alive = units[:, :, 12] > 0
    present, maximum, reset = reset_health(units, slots, meta, task, state[0, 280:].reshape(10, 6))
    if not np.all(arrays["frames"]["present"][frames] == present[:10]):
        raise ValueError("frames/present disagrees with unit_slots")
    if not np.array_equal(arrays["frames"]["alive"][frames], alive[:, :10]):
        raise ValueError("frames/alive disagrees with state")
    if ((hp[:, present] < 0).any() or not np.isin(units[:, present, 12], (0, 1)).all()
            or not np.array_equal(alive[:, present], hp[:, present] > 0)):
        raise ValueError("Inconsistent alive/HP for present units")
    hp[0, slots] = reset
    valid = present & alive[0] & (hp[0] > 0)
    if not all((valid & (TEAMS == j)).any() for j in (0, 1)):
        raise ValueError("Each team needs positive initial unit count and HP")

    # Official GameManager starts both old HP ratios at 1, even before reset zone effects.
    max_hp = np.zeros(20, np.float64)
    max_hp[slots] = maximum
    totals = (max_hp * present).reshape(2, 10).sum(axis=1)
    ratios = (hp * present).reshape(n + 1, 2, 10).sum(axis=2, dtype=np.float64) / totals
    ratios[0] = 1
    expected = np.diff(ratios[:, 0] - ratios[:, 1])
    expected[-1] += 1 if win else -1
    final = [ep["ally_hp_ratio"][i], ep["enemy_hp_ratio"][i]]
    errors = {
        "old_step_error": float(np.max(abs(expected - old))),
        "final_hp_error": float(np.max(abs(ratios[-1] - final))),
        "old_return_error": float(max(abs(ep["return"][i] - expected.sum()),
                                      abs(ep["return"][i] - old.sum(dtype=np.float64)))),
    }
    if any(not np.isfinite(value) or value > TOLERANCE for value in errors.values()):
        raise ValueError(f"Old reward reconstruction failed: {errors}")
    return Episode(span.seed, hp, alive, present, bool(win), winner, span.end_reason == 2, old, **errors)


def read_shard(source, tasks):
    shard = source.shard
    task_id, _, _ = shard.identity
    verified = verify_h5_shard(shard)
    if tasks and task_id not in tasks:
        raise ValueError(f"Missing task {task_id} in task bank")
    with h5py.File(shard.path, "r") as data:
        check_storage(data)
        meta = json.loads(data.attrs["metadata"])
        if "reward_relabel" in meta:
            raise ValueError(f"Already relabeled: {shard.path}")
        for key, value in shard.metadata.items():
            if key not in meta or meta[key] != value:
                raise ValueError(f"Manifest {key} differs from HDF5 in {shard.path}")
        if meta.get("label_source") != "executed_actions":
            raise ValueError(f"Expected executed_actions in {shard.path}")
        slots = np.asarray(meta["unit_slots"])
        if (slots.ndim != 1 or slots.dtype.kind not in "iu" or not np.isin(slots, np.arange(20)).all()
                or not np.array_equal(np.unique(slots), slots)):
            raise ValueError(f"Invalid unit_slots in {shard.path}")
        for name, count in (("n_ally", (slots < 10).sum()), ("n_enemy", (slots >= 10).sum())):
            if count != meta.get(name, count):
                raise ValueError(f"Invalid {name} in {shard.path}")
        spans = [span for span, _ in scan_h5_shard(shard, LIMIT)]
        for name in ("frames/state", "frames/avail_actions"):
            if name not in data:
                raise ValueError(f"Missing {name} in {shard.path}")
        for field, dtype in (("return", "float64"), ("trajectory_hash", "S64"), ("is_win", "uint8"),
                             ("winner", "int8"), ("ally_hp_ratio", "float32"), ("enemy_hp_ratio", "float32")):
            ds = data[f"episodes/{field}"]
            if ds.shape != (len(spans),) or ds.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid episodes/{field} in {shard.path}")
        arrays = {group: {key: ds[:] for key, ds in data[group].items()}
                  for group in ("episodes", "frames", "transitions")}
    if not verified.matches(shard):
        raise ValueError(f"Shard changed during audit: {shard.path}")
    episodes = []
    for i, span in enumerate(spans):
        try:
            episodes.append(read_episode(arrays, span, i, meta, slots, tasks.get(task_id)))
        except (ValueError, KeyError, IndexError) as error:
            raise ValueError(f"{shard.path} task={task_id} seed={span.seed}: {error}") from error
    return episodes
