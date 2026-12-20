"""Build a release on the destination filesystem and expose it with a single rename."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import h5py
import numpy as np

from src.tabx_reward.spec import POSITIVE_ALIVE, resolve_spec, reward_identity
from .reader import check_storage, discover, load_bank
from .relabel import process
from .verify import (
    check_file, check_records, check_splits, check_tree, manifest, mapping, preflight, shard_entry, summary_csv,
)


def _check_destination(root, output, sources):
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    dest = output.resolve()
    protected = {root.resolve()}
    for source in sources:
        protected.add(source.shard.path.parent)
        protected.update(parent for parent in source.shard.path.parents if parent.name == "data-merged")
    if any(dest.is_relative_to(p) for p in protected):
        raise ValueError(f"Output must be outside the input and original shard directories: {dest}")


def _write_shard(stage, source, identity, rewards):
    directory = stage / source.relative.parent
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f".{source.index}.tmp"
    with source.shard.path.open("rb") as src, tmp.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    if tmp.is_symlink() or tmp.stat().st_nlink != 1 or tmp.samefile(source.shard.path):
        raise ValueError(f"Expected independent copy {tmp}")
    with h5py.File(tmp, "r+") as data:
        check_storage(data)
        meta = json.loads(data.attrs["metadata"])
        data.attrs["metadata"] = json.dumps({**meta, "reward_relabel": identity}, sort_keys=True)
        data["transitions/reward"][:, 0] = rewards
        issued = data["transitions/reward"][:, 0]
        offsets = data["episodes/step_offsets"][:]
        data["episodes/return"][:] = [issued[a:b].sum(dtype=np.float64) for a, b in zip(offsets, offsets[1:])]
    check_file(source, tmp, identity, rewards)
    entry = shard_entry(source, tmp)
    tmp.rename(directory / entry["path"])
    return entry


def publish(root, output, bank, reference=None):
    if bank is None:
        raise ValueError("Publishing requires a task bank")
    bank_hash, tasks = load_bank(bank)
    sources = discover(root, bank_hash, full=True)
    _check_destination(root, output, sources)
    expected_keys = preflight(sources, reference)
    identity = reward_identity(POSITIVE_ALIVE)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        entries = defaultdict(list)
        with (stage / "shard_map.jsonl").open("x") as log:
            def write(source, episodes, rewards):
                entry = _write_shard(stage, source, identity, rewards)
                entries[source.relative.parent].append(entry)
                print(json.dumps(mapping(source, entry, episodes)), file=log, flush=True)

            summary, keys = process(sources, tasks, write)
        check_splits(sources, summary, keys, expected_keys)
        for directory, items in entries.items():
            new = manifest(root, directory, items, identity)
            (stage / directory / "manifest.json").write_text(json.dumps(new, indent=2) + "\n")
        check_tree(stage, sources)
        records_check = check_records(root, stage, keys)
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                             text=True, capture_output=True)
        report = dict(
            reward_relabel=identity, spec=resolve_spec(POSITIVE_ALIVE), bank_hash=bank_hash,
            source=str(root.resolve()), tool_commit=git.stdout.strip() or None,
            created_at=datetime.now(timezone.utc).isoformat(), records_check=records_check,
            outcome_source="EPyMARL episodes/is_win and winner, post-action elimination and raw HP timeout",
            reference_run=str(reference.resolve()) if reference else None, summary=summary,
        )
        (stage / "relabel_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (stage / "task_summary.csv").write_text(summary_csv(summary))
        _check_destination(root, output, sources)
        stage.rename(output)
        return report
    except Exception as error:
        (stage / "FAILED.txt").write_text(f"{error}\n")
        raise ValueError(f"Release not published. Diagnostics in {stage}: {error}") from error
