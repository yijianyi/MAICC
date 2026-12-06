"""Create MAICC train and validation views of paired TABX HDF5 shards."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import h5py

from .h5_records import discover_h5_inputs


def read_collections(source):
    collections = defaultdict(lambda: defaultdict(dict))
    seen_seeds = defaultdict(set)
    for shard in discover_h5_inputs([source]).values():
        task, tier, _ = shard.identity
        if Path(task).name != task or task == ".." or tier not in {"half", "high"}:
            raise ValueError(f"Expected a task ID and half/high tier in {shard.path}")
        by_seeds = collections[task][tier]
        if by_seeds and next(iter(by_seeds.values())).metadata != shard.metadata:
            raise ValueError(f"More than one {tier} collection for task {task}. Select one published batch.")
        with h5py.File(shard.path, "r") as data:
            if data.attrs.get("schema_version") != "tabx-hdf5-2":
                raise ValueError(f"Expected tabx-hdf5-2 in {shard.path}")
            dataset = data.get("episodes/seed")
            if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 1 or dataset.dtype.name != "int64":
                raise ValueError(f"Invalid episode seed dataset in {shard.path}")
            seeds = tuple(sorted(map(int, dataset[:])))
        used = seen_seeds[task, tier]
        if not seeds or len(set(seeds)) != len(seeds) or used.intersection(seeds):
            raise ValueError(f"Missing or repeated episode seeds in {shard.path}")
        used.update(seeds)
        by_seeds[seeds] = shard
    if not collections:
        raise ValueError(f"No published TABX HDF5 shards found in {source}")
    return collections


def validation_groups(collections, val_pairs, seed):
    held_out = {}
    for task, tiers in collections.items():
        if set(tiers) != {"half", "high"}:
            raise ValueError(f"Task {task} requires both half and high collections")
        if tiers["half"].keys() != tiers["high"].keys():
            raise ValueError(f"Task {task} has different seed groups in half and high")
        candidates = sorted(tiers["half"])
        if len(candidates) <= val_pairs:
            raise ValueError(f"Task {task} needs a training pair after holding out {val_pairs} pair(s)")
        held_out[task] = set(random.Random(f"{seed}:{task}").sample(candidates, val_pairs))
    return held_out


def write_view(directory, by_seeds, groups):
    directory.mkdir(parents=True)
    shards = [by_seeds[seeds] for seeds in sorted(groups)]
    entries = []
    for index, shard in enumerate(shards):
        name = f"{index:06d}-{shard.sha256[:12]}.h5"
        (directory / name).symlink_to(shard.path)
        entries.append({"path": name, "bytes": shard.size, "sha256": shard.sha256})
    manifest = {"metadata": shards[0].metadata, "shards": entries}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return sum(len(seeds) for seeds in groups)


def split(source, output, val_pairs, seed):
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if output.is_relative_to(source):
        raise ValueError("Choose an output directory outside the original collection")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")

    collections = read_collections(source)
    held_out = validation_groups(collections, val_pairs, seed)
    task_counts = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tabx-split-", dir=output.parent) as scratch:
        stage = Path(scratch) / "view"
        for task, tiers in sorted(collections.items()):
            held = held_out[task]
            counts = {
                "train_episodes": 0,
                "val_episodes": 0,
                "val_seeds": sorted(seed_id for group in held for seed_id in group),
            }
            for tier, by_seeds in sorted(tiers.items()):
                counts["train_episodes"] += write_view(stage / "train" / task / tier, by_seeds, by_seeds.keys() - held)
                counts["val_episodes"] += write_view(stage / "val" / task / tier, by_seeds, held)
            task_counts[task] = counts
        summary = {
            "source": str(source),
            "seed": seed,
            "val_pairs_per_task": val_pairs,
            "train_episodes": sum(counts["train_episodes"] for counts in task_counts.values()),
            "val_episodes": sum(counts["val_episodes"] for counts in task_counts.values()),
            "tasks": task_counts,
        }
        (stage / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Published data-merged root or a single collection batch")
    parser.add_argument("output", type=Path, help="New directory for train and val manifests")
    parser.add_argument("--val-pairs", type=int, default=1, help="Paired half/high shards held out per task")
    parser.add_argument("--seed", type=int, default=0, help="Fixed split seed")
    args = parser.parse_args()
    if args.val_pairs < 1:
        parser.error("--val-pairs must be positive")
    try:
        summary = split(args.source, args.output, args.val_pairs, args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"TABX split failed: {error}\n")
    print(f"{len(summary['tasks'])} tasks, "
          f"{summary['train_episodes']} train episodes, {summary['val_episodes']} validation episodes")
    output = args.output.expanduser().resolve()
    print(f"TRAIN={output / 'train'}")
    print(f"VAL={output / 'val'}")
    print(f"Summary: {output / 'split_summary.json'}")


if __name__ == "__main__":
    main()
