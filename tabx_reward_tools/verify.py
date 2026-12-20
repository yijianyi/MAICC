"""Source protection, MAICC split checks and full verification of a published release."""

from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import h5py
import numpy as np

from src.tabx_maicc.h5_records import file_digest, verify_h5_shard
from src.tabx_reward.spec import POSITIVE_ALIVE, resolve_spec, reward_identity, validate_reward_identity
from .reader import LIMIT, check_storage, discover, load_bank
from .relabel import process


# Acceptance counts for the specific 1206 collection, not a general TABX schema constraint.
BANK_1206 = "775cee683a650a726f056f05a20b1dc67d9b09104ceff9fb26ca0d11b4ac6887"
COUNTS_1206 = {"train": (30, 3720, 29544, 5155803), "val": (30, 60, 456, 83622)}


def preflight(sources, reference):
    """Reject partial inputs and mismatched reference views before copying any data."""
    expected_keys = {}
    for split in ("train", "val"):
        selected = [s for s in sources if s.split == split]
        if sources[0].shard.metadata["bank_hash"] == BANK_1206:
            count = len({s.shard.identity[0] for s in selected})
            if (count, len(selected)) != COUNTS_1206[split][:2]:
                raise ValueError(f"Incomplete 1206 {split}: {count} tasks, {len(selected)} shards")
        if reference is not None:
            filename = "train_split.json" if split == "train" else "validation_split.json"
            original = json.loads((reference / filename).read_text())
            expected_keys[split] = original["episodes"]
            files = {f"{s.collection}/{s.shard.sha256}": {"sha256": s.shard.sha256, "bytes": s.shard.size}
                     for s in selected}
            if files != {k: v["files"]["shard"] for k, v in original["records"].items()}:
                raise ValueError(f"Shard SHA-256 or bytes differ from {filename}")
    return expected_keys


def check_splits(sources, summary, keys, expected_keys):
    by_tier = defaultdict(set)
    for split, names in keys.items():
        for key in names:
            _, task, tier, _, seed = key.split("/")
            by_tier[split, task, tier].add(seed)
        if expected_keys and expected_keys[split] != sorted(names):
            raise ValueError(f"Episode keys or order differ from the reference {split} split")
        if sources[0].shard.metadata["bank_hash"] == BANK_1206:
            stats = summary["splits"][split]
            count = len({s.shard.identity[0] for s in sources if s.split == split})
            actual = count, stats["shards"], stats["episodes"], stats["steps"]
            if actual != COUNTS_1206[split]:
                raise ValueError(f"Incomplete 1206 {split}: got {actual}, expected {COUNTS_1206[split]}")
    for split, task, _ in list(by_tier):
        if by_tier[split, task, "half"] != by_tier[split, task, "high"]:
            raise ValueError(f"Unpaired half/high seeds for {split}/{task}")


def check_file(source, path, identity, rewards):
    """Compare all data after closing the writable copy. Source has only read handles."""
    if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1 or path.samefile(source.shard.path):
        raise ValueError(f"Output must be an independent regular file: {path}")
    with h5py.File(source.shard.path, "r") as old, h5py.File(path, "r") as new:
        check_storage(new)
        meta = json.loads(old.attrs["metadata"])
        actual = json.loads(new.attrs["metadata"])
        validate_reward_identity(actual.get("reward_relabel"), identity["mode"], source=str(path))
        if actual != {**meta, "reward_relabel": identity}:
            raise ValueError(f"Changed HDF5 metadata in {path}")

        def compare_attrs(a, b, skip=()):
            if a.attrs.keys() != b.attrs.keys() or any(
                    not np.array_equal(a.attrs[k], b.attrs[k]) for k in a.attrs if k not in skip):
                raise ValueError(f"Changed attributes at {a.name} in {path}")

        compare_attrs(old, new, ("metadata",))
        if old.keys() != new.keys():
            raise ValueError(f"Changed groups in {path}")
        for group in old:
            compare_attrs(old[group], new[group])
            if old[group].keys() != new[group].keys():
                raise ValueError(f"Changed datasets in {path}")
            for key, a in old[group].items():
                b = new[group][key]
                compare_attrs(a, b)
                if a.dtype != b.dtype or a.shape != b.shape:
                    raise ValueError(f"Changed shape or dtype at {a.name} in {path}")
                if a.name not in ("/transitions/reward", "/episodes/return"):
                    if a[:].tobytes() != b[:].tobytes():
                        raise ValueError(f"Changed non-reward dataset {a.name} in {path}")
        issued = new["transitions/reward"][:, 0]
        if not np.array_equal(issued, rewards):
            raise ValueError(f"Replayed transitions/reward differs in {path}")
        frames, steps = new["episodes/frame_offsets"][:], new["episodes/step_offsets"][:]
        for i, digest in enumerate(new["episodes/trajectory_hash"][:]):
            f, s = slice(*frames[i:i + 2]), slice(*steps[i:i + 2])
            actual_hash = sha256()
            for name, span in (("frames/obs", f), ("frames/state", f), ("transitions/actions", s)):
                actual_hash.update(np.ascontiguousarray(new[name][span]))
            if actual_hash.hexdigest().encode() != digest:
                raise ValueError(f"Changed trajectory_hash in {path} episode {i}")
            if new["episodes/return"][i] != issued[s].sum(dtype=np.float64):
                raise ValueError(f"Incorrect episodes/return in {path} episode {i}")
    verify_h5_shard(source.shard)


def shard_entry(source, path):
    digest = file_digest(path)
    if digest == source.shard.sha256:
        raise ValueError(f"Unchanged shard SHA-256 at {path}")
    return {"path": f"{source.index:06d}-{digest[:12]}.h5", "bytes": path.stat().st_size, "sha256": digest}


def mapping(source, entry, episodes):
    task, tier, checkpoint = source.shard.identity
    return dict(split=source.split, task=task, tier=tier, checkpoint_hash=checkpoint,
                source_path=str(source.relative), source_sha256=source.shard.sha256,
                new_path=str(source.relative.with_name(entry["path"])), new_sha256=entry["sha256"],
                episodes=len(episodes), steps=sum(ep.length for ep in episodes))


def manifest(root, directory, entries, identity):
    original = json.loads((root / directory / "manifest.json").read_text())
    meta = {**original["metadata"], "reward_relabel": identity}
    return {**original, "metadata": meta, "shards": entries}


def summary_csv(summary):
    buf = io.StringIO()
    rows = summary["by_task_tier"]
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def check_tree(output, sources):
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"Invalid release directory: {output}")
    expected = {s.relative.parent / "manifest.json" for s in sources}
    actual = set()
    for p in output.rglob("*"):
        if p.is_symlink() or (not p.is_dir() and (not p.is_file() or p.stat().st_nlink != 1)):
            raise ValueError(f"Linked or non-regular output: {p}")
        if p.name == "manifest.json":
            actual.add(p.relative_to(output))
        if p.name == "obs_flat.npy":
            raise ValueError(f"Unexpected NPY input {p}")
    if actual != expected or len(list(output.rglob("*.h5"))) != len(sources):
        raise ValueError("Unexpected manifest or shard inventory in output")


def check_records(root, output, keys):
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return "skipped (PyTorch unavailable)"
    from src.tabx_maicc.data import Records, trajectory_features

    for split, names in keys.items():
        old, new = (Records([base / split], LIMIT, "behavior") for base in (root, output))
        for records in (old, new):
            if records.metadata["episodes"] != sorted(names):
                raise ValueError(f"MAICC episode keys or order changed in {split}")
        for i, (a, b) in enumerate(zip(old.episodes, new.episodes)):
            if a.length != b.length or a.columns != b.columns or a.h5 != b.h5:
                raise ValueError(f"Changed MAICC episode bounds: {a.key}")
            before, after = old.load(i), new.load(i)
            for name in ("obs", "actions", "terminated", "alive"):
                if not np.array_equal(getattr(before, name), getattr(after, name)):
                    raise ValueError(f"Changed MAICC {name}: {a.key}")
            rewards = torch.from_numpy(after.rewards)
            rtg, post = trajectory_features(rewards, torch.from_numpy(after.terminated), 2)
            if (torch.any(rtg[1:] > rtg[:-1]) or rtg[0].item() != after.rewards.sum(dtype=np.float64)
                    or post[:-1, 2].any() or bool(post[-1, 2]) != (rtg[0].item() == 2)):
                raise ValueError(f"Invalid MAICC RTG or Completion: {a.key}")
    return "passed"


def verify(root, output, bank=None, reference=None):
    bank_hash, tasks = load_bank(bank)
    sources = discover(root, bank_hash, full=True)
    expected_keys = preflight(sources, reference)
    check_tree(output, sources)
    identity = reward_identity(POSITIVE_ALIVE)
    report = json.loads((output / "relabel_report.json").read_text())
    validate_reward_identity(report["reward_relabel"], POSITIVE_ALIVE, source="report")
    if report["spec"] != resolve_spec(POSITIVE_ALIVE) or report["bank_hash"] != sources[0].shard.metadata["bank_hash"]:
        raise ValueError("Incorrect audit spec or bank_hash")
    entries, rows, published = defaultdict(list), [], {}
    for directory in {s.relative.parent for s in sources}:
        published[directory] = json.loads((output / directory / "manifest.json").read_text())

    def compare(source, episodes, rewards):
        parent = source.relative.parent
        entry = published[parent]["shards"][source.index]
        name = entry["path"]
        if Path(name).name != name or not name.endswith(".h5"):
            raise ValueError(f"Invalid output path {name}")
        path = output / parent / name
        check_file(source, path, identity, rewards)
        expected = shard_entry(source, path)
        if entry != expected:
            raise ValueError(f"Invalid output manifest hash, size or name for {path}")
        entries[parent].append(expected)
        rows.append(mapping(source, entry, episodes))

    summary, keys = process(sources, tasks, compare)
    check_splits(sources, summary, keys, expected_keys)
    for directory, items in entries.items():
        if published[directory] != manifest(root, directory, items, identity):
            raise ValueError(f"Incorrect manifest for {directory}")
    if rows != [json.loads(line) for line in (output / "shard_map.jsonl").read_text().splitlines()]:
        raise ValueError("Incorrect shard_map.jsonl")
    if summary != report["summary"] or summary_csv(summary) != (output / "task_summary.csv").read_text():
        raise ValueError("Incorrect summary statistics")
    return dict(summary=summary, records_check=check_records(root, output, keys))
