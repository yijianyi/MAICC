#!/usr/bin/env python3
"""Inspect TABX MAICC offline labels with Python 3.10+, numpy and h5py.

    python tools/tabx_action_stats.py --run-dir "$BASE_RUN" --expect-tasks 30 --output stats
    python tools/tabx_action_stats.py --train-records "$SPLIT/train" --tasks 130 --output pilot

Only one task is held in memory. Output is a self-contained report.html and CSV
tables. Mixed pools live decisions, not the two tiers' percentages. All steps and
slots in the tables are one-based. No model, simulator, GPU or network is needed.
"""

import argparse
import csv
import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

# Distances are small per-slot matrix products. Large BLAS pools slow them down.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import h5py
import numpy as np

ACTIONS = ("up", "down", "left", "right", "attack", "turn_right", "turn_left", "idle")
TIERS = ("half", "high", "mixed")
CONDITIONS = ("obs", "history", "history_rtg")
SLOTS, FEATURES, N = 10, 378, len(ACTIONS)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_records(root):
    """Allow a copy of the split with different mount paths and intact hashes."""
    records = {}
    for manifest in sorted(root.rglob("manifest.json")):
        spec = load_json(manifest)
        if "shards" not in spec:
            continue
        meta = spec["metadata"]
        for entry in spec["shards"]:
            key = "h5/{task_id}/{tier}/{checkpoint_hash}/".format(**meta) + entry["sha256"]
            if key in records:
                raise ValueError(f"Duplicate shard {key} in {manifest}")
            records[key] = {"path": str(manifest.parent / entry["path"]), "files": {"shard": entry}}
    if not records:
        raise ValueError(f"No TABX shard manifests in {root}")
    return records


def inputs(args):
    config, split = {}, None
    if args.run_dir:
        run = load_json(args.run_dir / "run.json")
        if run.get("action_labels", "behavior") != "behavior":
            raise ValueError("Expected an offline TABX run with behavior labels")
        config = run["config"]
        split = load_json(args.run_dir / "train_split.json")
    records = manifest_records(args.train_records) if args.train_records else split["records"]
    tasks = {}
    for key, record in records.items():
        fmt, task, tier, checkpoint, digest = key.split("/")
        if fmt != "h5" or not task.isdecimal() or tier not in TIERS[:2]:
            raise ValueError(f"Expected h5/<task>/half or high/<checkpoint>/<digest>, got {key}")
        if args.tasks and task not in args.tasks:
            continue
        if split and key not in split["records"]:
            raise ValueError(f"Shard is not in train_split.json: {key}")
        info = record["files"]["shard"]
        if digest != info["sha256"]:
            raise ValueError(f"Inconsistent shard identity: {key}")
        tasks.setdefault(task, []).append((tier, checkpoint, Path(record["path"]), info))
    expected = set(args.tasks or (split["episodes_per_task"] if split else tasks))
    if not tasks or set(tasks) != expected:
        raise ValueError(f"Missing or unexpected tasks: {sorted(expected ^ set(tasks))}")
    if args.expect_tasks is not None and len(tasks) != args.expect_tasks:
        raise ValueError(f"Expected {args.expect_tasks} tasks, found {len(tasks)}")
    if split:
        if len(set(split["episodes"])) != len(split["episodes"]):
            raise ValueError("Repeated episode key in train_split.json")
        missing = [k for k in split["records"] if k.split("/")[1] in tasks and k not in records]
        if missing:
            raise ValueError(f"Missing training shard: {missing[0]}")
    scale = np.ones(FEATURES, np.float32)
    if config.get("normalize_observations", False):
        scale = np.asarray(config["observation_scaling"]["scale"], dtype=np.float32)
        if scale.shape != (FEATURES,) or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Invalid training observation scale")
    return (
        tasks,
        split,
        int(config.get("episode_limit", 512)),
        scale,
        config.get("tabx_reward_mode", "legacy" if split else None),
    )


@dataclass
class Episode:
    actions: np.ndarray
    legal: np.ndarray | None
    obs: np.ndarray
    row: np.ndarray
    rtg: np.ndarray


def read_shard(task, tier, checkpoint, path, info, limit):
    if path.stat().st_size != info["bytes"]:
        raise ValueError(f"Shard size mismatch: {path}")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs.get("metadata", "{}"))
        identity = {"task_id": task, "tier": tier, "checkpoint_hash": checkpoint}
        if f.attrs.get("schema_version") != "tabx-hdf5-2" or any(
            k in meta and str(meta[k]) != v for k, v in identity.items()
        ):
            raise ValueError(f"TABX identity or schema mismatch: {path}")
        seeds = f["episodes/seed"][:]
        lengths = f["episodes/length"][:]
        frames, steps = (f[f"episodes/{kind}_offsets"][:] for kind in ("frame", "step"))
        if (
            len(seeds) != len(lengths)
            or np.any(lengths < 1)
            or frames[0]
            or steps[0]
            or not np.array_equal(np.diff(frames), lengths + 1)
            or not np.array_equal(np.diff(steps), lengths)
        ):
            raise ValueError(f"Invalid episode offsets: {path}")
        nf, ns = frames[-1], steps[-1]
        shapes = {
            "frames/alive": (nf, SLOTS),
            "frames/present": (nf, SLOTS),
            "frames/obs": (nf, SLOTS, FEATURES),
            "transitions/actions": (ns, SLOTS, 1),
            "transitions/reward": (ns, 1),
        }
        if "frames/avail_actions" in f:
            shapes["frames/avail_actions"] = (nf, SLOTS, N)
        for name, shape in shapes.items():
            if name not in f or f[name].shape != shape:
                raise ValueError(f"Expected {name} {shape} in {path}")

        def binary(name):
            values = f[name][:]
            if not np.all((values == 0) | (values == 1)):
                raise ValueError(f"Expected a binary mask in {path}, {name}")
            return values.astype(bool)

        active = binary("frames/alive") & binary("frames/present")
        masks = None
        if "frames/avail_actions" in f:
            masks = np.packbits(binary("frames/avail_actions"), axis=-1)[..., 0]
        actions = f["transitions/actions"][:, :, 0]
        rewards = f["transitions/reward"][:, 0].astype(np.float32)
        obs = f["frames/obs"][:]
        for seed, start, offset, length in zip(seeds, frames, steps, lengths):
            if length > limit and meta.get("reward_relabel", {}).get("mode") == "positive_alive_v1":
                raise ValueError(f"Truncated positive_alive_v1 episode in {path}")
            length = min(length, limit)
            # Each episode has an extra terminal observation with no action.
            fr, tr = slice(start, start + length), slice(offset, offset + length)
            live = active[fr]
            if not live.any():
                continue
            a = actions[tr]
            if np.any((a[live] < 0) | (a[live] >= N)) or not np.isfinite(rewards[tr]).all():
                raise ValueError(f"Invalid live label or reward in {path}, seed {seed}")
            # Store only live observations, preserving the original slot IDs.
            x = obs[fr][live]
            np.nan_to_num(x, copy=False, nan=0, posinf=0, neginf=0)
            x[x == 0] = 0.0  # Canonicalize signed zero for exact byte comparisons.
            row = np.zeros(live.shape, dtype=np.int32)
            row[live] = np.arange(len(x))
            r = rewards[tr]
            rtg = r.sum() - np.r_[np.float32(0), r.cumsum()[:-1]]
            yield (
                int(seed),
                Episode(
                    np.where(live, a, -1).astype(np.int8),
                    None if masks is None else masks[fr].copy(),
                    x,
                    row,
                    rtg,
                ),
            )


def read_task(task, shards, split, limit):
    episodes, keys = {}, set()
    for tier, checkpoint, path, info in sorted(shards):
        for seed, episode in read_shard(task, tier, checkpoint, path, info, limit):
            if (seed, tier) in episodes:
                raise ValueError(f"Duplicate seed {seed} for {task}/{tier}")
            episodes[seed, tier] = episode
            keys.add(f"h5/{task}/{tier}/{checkpoint}/seed-{seed}")
    if split:
        expected = {k for k in split["episodes"] if k.startswith(f"h5/{task}/")}
        if keys != expected or len(keys) != split["episodes_per_task"][task]:
            raise ValueError(f"Episode IDs disagree with train_split.json for task {task}")
    seeds = sorted({seed for seed, _ in episodes})
    if not seeds or len(episodes) != 2 * len(seeds):
        raise ValueError(f"Task {task} needs matching Half and High seeds")
    # Consecutive rows 2*i, 2*i+1 always represent the same environment seed.
    return seeds, [episodes[seed, tier] for seed in seeds for tier in TIERS[:2]]


def ratio(x, n):
    return float(x / n) if n else None


def entropy(p):
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


@dataclass
class Conditional:
    """All rates are weighted by decisions, including when pooling tasks."""

    total: int = 0
    repeated: int = 0
    conflicting: int = 0
    covered: int = 0
    dominant: int = 0
    two: int = 0
    first: float = 0
    second: float = 0
    bits: float = 0

    def add(self, counts, minimum, *, neighbors=False):
        sizes = counts.sum(axis=1)
        if not neighbors:
            self.total += int(sizes.sum())
            self.repeated += int(sizes[sizes >= 2].sum())
            self.conflicting += int(sizes[(counts > 0).sum(axis=1) >= 2].sum())
        keep = sizes >= minimum
        if not keep.any():
            return
        h, n = counts[keep], sizes[keep]
        # A neighborhood represents one held-out query, not k extra decisions.
        w = np.ones_like(n) if neighbors else n
        ordered = np.sort(h, axis=1)
        a, b = ordered[:, -1], ordered[:, -2]
        self.covered += int(w.sum())
        self.first += float(w @ (a / n))
        self.second += float(w @ (b / n))
        self.bits += float(w @ entropy(h / n[:, None]))
        self.dominant += int(w[5 * a >= 4 * n].sum())
        self.two += int(w[(10 * b >= 3 * n) & (5 * (a + b) >= 4 * n)].sum())

    def summary(self, knn):
        return {
            "total": self.total,
            "covered": self.covered,
            "coverage": ratio(self.covered, self.total),
            "repeated": None if knn else self.repeated,
            "conflicting": None if knn else self.conflicting,
            "conflict_rate": None if knn else ratio(self.conflicting, self.repeated),
            "mean_p1": ratio(self.first, self.covered),
            "mean_p2": ratio(self.second, self.covered),
            "entropy_bits": ratio(self.bits, self.covered),
            "dominant": ratio(self.dominant, self.covered),
            "two_candidates": ratio(self.two, self.covered),
        }


class Stats:
    def __init__(self, k):
        self.episodes = 0
        self.missing_masks = 0
        self.counts = np.zeros((2, N), dtype=np.int64)
        self.pairs = np.zeros(4, dtype=np.int64)  # Matched, disagreeing, same with RTG
        modes = CONDITIONS + (("knn",) if k else ())
        self.conditional = {mode: [Conditional() for _ in TIERS] for mode in modes}

    def merge(self, other):
        self.episodes += other.episodes
        self.missing_masks += other.missing_masks
        self.counts += other.counts
        self.pairs += other.pairs
        for mode, groups in self.conditional.items():
            for target, source in zip(groups, other.conditional[mode]):
                for key, value in vars(source).items():
                    setattr(target, key, getattr(target, key) + value)

    def summary(self):
        dist = []
        for tier, h in zip(TIERS, (*self.counts, self.counts.sum(axis=0))):
            n = int(h.sum())
            p = h / n
            best, second = np.argsort(-h, kind="stable")[:2]
            dist.append(
                {
                    "tier": tier,
                    "episodes": self.episodes // (1 if tier == "mixed" else 2),
                    "decisions": n,
                    "counts": h.tolist(),
                    "probs": p.tolist(),
                    "entropy_bits": float(entropy(p)),
                    "top1": ACTIONS[best],
                    "p1": float(p[best]),
                    "top2": ACTIONS[second],
                    "p2": float(p[second]),
                }
            )
        return {
            "distribution": dist,
            "pairs": self.pairs.tolist(),
            "missing_masks": self.missing_masks,
            "conditions": {m: [c.summary(m == "knn") for c in rows] for m, rows in self.conditional.items()},
        }


def neighbors(metrics, eligible, x, ids, actions, scale, k, rng):
    """Compare same-step/slot/legal-set/last-three-action queries across seeds."""
    tier = ids % 2
    for group, n in zip(metrics, (np.sum(tier == 0), np.sum(tier == 1), len(ids))):
        group.total += int(n)
    _, inv, sizes = np.unique(eligible, return_inverse=True, return_counts=True)
    for code in np.flatnonzero(sizes > k):
        # Randomize tie ordering reproducibly so Half does not always win ties.
        pos = rng.permutation(np.flatnonzero(inv == code))
        seeds = ids[pos] // 2
        if len(np.unique(seeds)) <= k:
            continue
        values = (x[pos] / scale).astype(np.float64)
        values = values[:, (values != values[0]).any(axis=0)]
        norm = (values * values).sum(axis=1)
        distances = norm[:, None] + norm[None, :] - 2 * (values @ values.T)
        distances[seeds[:, None] == seeds[None, :]] = np.inf
        for i, group in enumerate(metrics):
            if i < 2:
                subset = np.flatnonzero(tier[pos] == i)
                if len(subset) <= k:
                    continue
                d, labels = distances[np.ix_(subset, subset)], actions[pos[subset]]
            else:
                # At most one neighbor per seed, even when both tiers qualify.
                d, labels = distances, actions[pos]
                order = seeds.argsort(kind="stable")
                same = np.flatnonzero(np.diff(seeds[order]) == 0)
                left, right = order[same], order[same + 1]
                closer = d[:, left] <= d[:, right]
                d[:, left] = np.where(closer, d[:, left], np.inf)
                d[:, right] = np.where(closer, np.inf, d[:, right])
            nearest = np.argpartition(d, k - 1, axis=1)[:, :k]
            counts = np.zeros((len(d), N), dtype=np.int64)
            np.add.at(counts, (np.arange(len(d))[:, None], labels[nearest]), 1)
            group.add(counts, k, neighbors=True)


def group_ids(*columns):
    """Intern tuples by exact equality without rounding floats or hashing them."""
    row = np.ascontiguousarray(np.column_stack(columns))
    keys = row.view(np.dtype((np.void, row.strides[0]))).reshape(-1)
    return np.unique(keys, return_inverse=True)[1].reshape(-1)


def analyze(task, seeds, episodes, scale, args, steps_writer):
    stats = Stats(args.neighbors)
    size = stats.episodes = len(episodes)
    length = max(len(ep.actions) for ep in episodes)
    a = np.full((size, length, SLOTS), -1, dtype=np.int8)
    # An absent mask is never equated with a recorded mask, including all-legal.
    legal = np.full_like(a, 256, dtype=np.uint16)
    rtg = np.zeros((size, length), dtype=np.float32)
    for i, ep in enumerate(episodes):
        end = len(ep.actions)
        a[i, :end], rtg[i, :end] = ep.actions, ep.rtg
        if ep.legal is None:
            stats.missing_masks += 1
        else:
            legal[i, :end] = ep.legal
    rng = np.random.default_rng(int(task))
    # A prefix ID includes the last decision time, group and action. Build the
    # current groups before advancing the prefixes so no target leaks into its key.
    past = np.zeros((2, size, SLOTS), dtype=np.int64)
    examples = {mode: [] for mode in CONDITIONS}
    for t in range(length):
        for slot in np.flatnonzero((a[:, t] >= 0).any(axis=0)):
            ids = np.flatnonzero(a[:, t, slot] >= 0)
            labels, masks = a[ids, t, slot], legal[ids, t, slot]
            x = np.stack([episodes[i].obs[episodes[i].row[t, slot]] for i in ids])
            obs_id = group_ids(group_ids(x), masks)
            history = group_ids(past[0, ids, slot], obs_id)
            with_rtg = group_ids(past[1, ids, slot], obs_id, rtg[ids, t])
            past[:, ids, slot] = (t * size + np.stack([history, with_rtg]) + 1) * N + labels
            pair_counts = []
            for mode, groups in zip(CONDITIONS, (obs_id, history, with_rtg)):
                bins = (groups * 2 + ids % 2) * N + labels
                h = np.bincount(bins, minlength=(groups.max() + 1) * 2 * N).reshape(-1, 2, N)
                pool = h.sum(axis=1)
                for acc, counts in zip(stats.conditional[mode], (h[:, 0], h[:, 1], pool)):
                    acc.add(counts, args.min_count)
                if mode != "obs":
                    z = np.full(size, -1, dtype=int)
                    z[ids] = groups
                    matched = (z[::2] >= 0) & (z[::2] == z[1::2])
                    diff = a[::2, t, slot] != a[1::2, t, slot]
                    pair_counts.extend([int(matched.sum()), int((matched & diff).sum())])
                support = pool.sum(axis=1)
                for g in np.flatnonzero((support >= args.min_count) & ((pool > 0).sum(axis=1) >= 2)):
                    rows = examples[mode]
                    if len(rows) == 10 and support[g] <= rows[-1]["n"]:
                        continue
                    seed = seeds[ids[np.flatnonzero(groups == g)[0]] // 2]
                    rows.append(
                        {
                            "task": task,
                            "step": t + 1,
                            "slot": int(slot + 1),
                            "n": int(support[g]),
                            "example_seed": seed,
                            "counts": h[g].tolist(),
                        }
                    )
                    rows.sort(key=lambda r: -r["n"])
                    del rows[10:]
            if args.neighbors and t >= 32:
                key = masks.astype(np.int32)
                for prev in range(t - 3, t):
                    key = key * (N + 1) + (a[ids, prev, slot] + 1)
                neighbors(stats.conditional["knn"], key, x, ids, labels, scale, args.neighbors, rng)
            counts = np.bincount((ids % 2) * N + labels, minlength=2 * N).reshape(2, N)
            stats.counts += counts
            stats.pairs += pair_counts
            steps_writer.writerow([task, t + 1, slot + 1, *pair_counts, *counts.ravel(), *counts.sum(axis=0)])
    result = stats.summary()
    result["examples"] = examples
    return stats, result


PAIR_FIELDS = ("paired_history", "different_history", "paired_history_rtg", "different_history_rtg")


def export(folder, data, args, reward_mode):
    def table(name, columns, rows):
        with (folder / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)

    fields = ("tier", "episodes", "decisions", "entropy_bits", "top1", "p1", "top2", "p2")
    table(
        "distribution.csv",
        ["task", *fields, *ACTIONS, *("p_" + a for a in ACTIONS)],
        (
            [task, *(row[k] for k in fields), *row["counts"], *row["probs"]]
            for task, d in data.items()
            for row in d["distribution"]
        ),
    )
    table(
        "conditional.csv",
        ["task", "condition", "tier", *Conditional().summary(False)],
        (
            [task, mode, tier, *row.values()]
            for task, d in data.items()
            for mode, groups in d["conditions"].items()
            for tier, row in zip(TIERS, groups)
        ),
    )
    table(
        "paired.csv",
        ["task", "seed_pairs", *PAIR_FIELDS, "disagree_rate", "disagree_rate_rtg"],
        (
            [task, d["distribution"][0]["episodes"], n, diff, nr, dr, ratio(diff, n), ratio(dr, nr)]
            for task, d in data.items()
            for n, diff, nr, dr in [d["pairs"]]
        ),
    )
    table(
        "examples.csv",
        [
            "task",
            "condition",
            "step",
            "slot",
            "example_seed",
            "n",
            *(f"{tier}_{a}" for tier in TIERS[:2] for a in ACTIONS),
        ],
        (
            [
                task,
                mode,
                ex["step"],
                ex["slot"],
                ex["example_seed"],
                ex["n"],
                *ex["counts"][0],
                *ex["counts"][1],
            ]
            for task, d in data.items()
            for mode, rows in d.get("examples", {}).items()
            for ex in rows
        ),
    )
    payload = {"min": args.min_count, "k": args.neighbors, "reward": reward_mode, "data": data}
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (folder / "report.html").write_text(REPORT.replace("__DATA__", raw), encoding="utf-8")


def run(args, folder):
    tasks, split, limit, scale, reward_mode = inputs(args)
    print(
        f"{len(tasks)} task(s), episode limit {limit}, min count {args.min_count}, k={args.neighbors}",
        flush=True,
    )
    total, results = Stats(args.neighbors), {}
    with (folder / "slot_step.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["task", "step", "slot", *PAIR_FIELDS, *(f"{tier}_{a}" for tier in TIERS for a in ACTIONS)]
        )
        for idx, task in enumerate(sorted(tasks, key=int), 1):
            print(f"[{idx}/{len(tasks)}] Task {task}, {len(tasks[task])} shards", flush=True)
            seeds, episodes = read_task(task, tasks[task], split, limit)
            stats, results[task] = analyze(task, seeds, episodes, scale, args, writer)
            del episodes
            total.merge(stats)
            print(f"  {len(seeds):,} seed pairs, {stats.counts.sum():,} live labels", flush=True)
            if stats.missing_masks:
                print(f"  Warning: {stats.missing_masks} episodes have no available-action masks", flush=True)
    if split and set(tasks) == set(split["episodes_per_task"]):
        expected = sum(b["actions"] for b in split["buckets"].values())
        if total.counts.sum() != expected:
            raise ValueError(f"Expected {expected} training labels, counted {total.counts.sum()}")
    results = {"all": total.summary(), **results}
    export(folder, results, args, reward_mode)
    print(f"Total: {total.episodes:,} episodes, {total.counts.sum():,} live labels")
    for row in results["all"]["distribution"]:
        print(f"{row['tier']:>5}: " + "  ".join(f"{a} {p:.2%}" for a, p in zip(ACTIONS, row["probs"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="Offline run with train_split.json and run.json")
    parser.add_argument(
        "--train-records", type=Path, help="Training manifests, e.g. data-split/train (also for moved files)"
    )
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--tasks", nargs="+", help="Task IDs, default: all training tasks")
    parser.add_argument("--expect-tasks", type=int, help="Check how many selected tasks were found")
    parser.add_argument("--min-count", type=int, default=20, help="Minimum exact group support (default 20)")
    parser.add_argument(
        "--neighbors",
        type=int,
        help="Distinct other seeds per neighborhood from step 33. "
        "Default 20 with --run-dir, 0 (off) for manifests alone.",
    )
    args = parser.parse_args()
    if not args.run_dir and not args.train_records:
        parser.error("Supply --run-dir or --train-records")
    if args.neighbors is None:
        args.neighbors = 20 if args.run_dir else 0
    if args.neighbors < 0 or args.neighbors == 1 or args.min_count < 2:
        parser.error("--min-count must be >= 2, --neighbors must be 0 or >= 2")
    if args.neighbors and not args.run_dir:
        parser.error("Use --run-dir for nearest neighbors so the training observation scale is known")
    dest = args.output.expanduser().resolve()
    if dest.exists():
        parser.error(f"Choose a new output directory, already exists: {dest}")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent, prefix=".action-stats-") as tmp:
            stage = Path(tmp) / "report"
            stage.mkdir()
            run(args, stage)
            stage.rename(dest)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"TABX action statistics failed: {exc}\n")
    print(f"Report: {dest / 'report.html'}")


REPORT = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MAICC · TABX 训练动作分布</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#182b40;background:#f4f6f8;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;
  font-variant-numeric:tabular-nums;--half:#2871bd;--high:#00836e;--mix:#8452b9;--line:#e4e9ef}
main{max-width:1060px;margin:auto;padding:32px 22px 54px}
header,.heading{display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap}
header{margin:0 2px 24px}
small{font-weight:700;letter-spacing:.13em;color:#496581}
h1,h2,h3,p{margin:0}h1{font-size:31px;letter-spacing:-.03em}h2{font-size:20px}h3{font-size:16px;margin:20px 0 8px}
section{background:white;border:1px solid var(--line);border-radius:14px;padding:22px 26px;margin-top:16px}
p,label,summary{font-size:14px;color:#52667b}
p{margin-top:6px}select{font:inherit;font-weight:600;color:#193d62;background:white;padding:8px;border:1px solid #bccbd8;border-radius:7px}
select,button,summary{cursor:pointer}summary{font-weight:650}details{margin-top:14px}
.scroll{overflow-x:auto;margin-top:10px}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{padding:8px;text-align:right;border-bottom:1px solid var(--line);font-size:14px}
th{font-size:13px;color:#50637a;font-weight:600}th:first-child,td:first-child{text-align:left}
tr:last-child td{border:none}tbody tr:hover{background:#f6f8fb}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
.track{display:flex;align-items:center;gap:10px}.track span{width:55px}
.track b{display:block;height:10px;flex:1;background:#edf1f6;border-radius:3px}
.track i{display:block;height:100%;border-radius:3px}
#bars{table-layout:fixed}#bars th:first-child{width:76px}
#bars th{text-align:left}#bars td{padding-block:6px}#bars th span{font-weight:400;margin-left:8px}
.strong{font-weight:700}button{color:#185c9b;background:none;border:0;padding:3px;font:inherit;font-weight:650;text-decoration:underline}
.note{border-left:3px solid #90a7c0;padding-left:12px;margin-top:14px}
.muted{color:#64748b}#tasks .track{min-width:118px}
@media(max-width:700px){
main{padding:18px 9px}section{padding:14px 10px}h1{font-size:26px}
th,td{padding:6px 4px;font-size:13px}#bars th:first-child{width:46px}
#bars th span{display:none}#bars .track{display:block}#bars .track b{height:6px}
select,button{font-size:16px;min-height:42px}
}
@media print{body{background:white}main{padding:0}section{break-inside:avoid}*{print-color-adjust:exact}}
</style></head><body><main>
<header><div><small>MAICC &nbsp; / &nbsp; TABX</small><h1>训练动作分布</h1><p id="scope" aria-live="polite"></p></div>
<label>统计范围 &nbsp;<select id="task"><option value="all">全部任务</option></select></label></header>
<section><div class="heading"><h2>动作占比</h2><p id="range"></p></div>
<table id="bars"></table>
<p id="mix"></p></section>
<section><div class="heading"><h2>相似决策下的动作选择</h2><label>匹配条件 &nbsp;<select id="mode"></select></label></div>
<p id="method"></p><div class="scroll"><table id="metrics"></table></div>
<p class="note">主动作占优指最高频动作占比 ≥ 80%。双峰候选指第二高频动作占比 ≥ 30%，且前两项合计 ≥ 80%。两项指标均按覆盖到的决策数加权，剩余样本可落在两类之外。</p>
<details><summary>统计方法与适用范围</summary>
<p>每条记录对应一名在场且存活的友方单位采取的一次动作。混合列合并两组计数后归一化。总览在各任务内分组，再按有效决策数汇总。统计使用原始离线标签，不含训练采样权重、DAgger 标签或模型检索到的上下文。</p>
<p>每个条件组内，P₁ 和 P₂ 分别是最高和第二高的动作占比。熵以 bit 为单位。条件统计表显示它们在已覆盖决策上的均值。覆盖率低时结果只反映重复出现的局面。破折号表示没有可统计样本。</p>
<p>各组独立计算覆盖率，覆盖范围可能不同。动作是离散类别，双峰候选用于定位分歧，不能据此推断完整模型输入下的多峰比例。步数和槽位从 1 开始。</p></details>
</section>
<section><h2>Half 与 High 的配对分歧</h2><p id="pair"></p>
<h3 id="exampleTitle"></h3><div class="scroll"><table id="examples"></table></div></section>
<section id="comparison"><h2>跨任务比较</h2><p id="order"></p>
<div class="scroll"><table id="tasks"></table></div></section>
</main>
<script>
const {data,min,k,reward}=__DATA__;
const el=id=>document.getElementById(id), fmt=n=>n.toLocaleString("zh-CN");
const pct=(v,d=1)=>v==null?"—":(v*100).toFixed(d)+"%";
const names=["上移","下移","左移","右移","攻击","右转","左转","静止"], tiers=["Half","High","混合"];
const colors=["var(--half)","var(--high)","var(--mix)"];
const methods={obs:["当前观测","当前局部观测和可用动作完全相同"],
  history:["局部历史","截至当前的局部观测、可用动作和此前执行的动作完全相同"],
  history_rtg:["局部历史 + RTG","在局部历史相同的基础上，逐步匹配训练轨迹的剩余回报（RTG）"]};
if(k) methods.knn=[k+" 个近邻","从第 33 步起，固定可用动作与过去 3 个动作，按训练预处理后的局部观测计算欧氏距离。排除自身种子，每个其他种子最多取 1 条，需凑齐 "+k+" 个近邻。"];
const tasks=Object.keys(data).filter(t=>t!=="all");
for(const t of tasks) el("task").add(new Option("任务 "+t,t));
if(tasks.length===1){el("task").value=tasks[0];el("task").parentElement.hidden=true}
for(const key in methods) el("mode").add(new Option(methods[key][0],key));
el("mode").value="history";
function table(id,heads,rows){
  el(id).innerHTML="<thead><tr>"+heads.map(v=>"<th>"+v+"</th>").join("")+"</tr></thead><tbody>"+
    rows.map(row=>"<tr>"+row.map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("")+"</tbody>";
}
const dot=i=>'<i class="dot" style="background:'+colors[i]+'"></i>'+tiers[i];
function bar(p,i,max=1,decimals=1){
  return p==null?"—":'<div class="track"><b><i style="background:'+colors[i]+';width:'+p/max*100+'%"></i></b><span>'+pct(p,decimals)+'</span></div>';
}
const actions=h=>h.map((n,i)=>n?names[i]+" "+fmt(n):"").filter(Boolean).join(" · ")||"—";
function render(){
  const task=el("task").value,mode=el("mode").value,d=data[task], dist=d.distribution;
  const scope=task==="all"?tasks.length+" 个任务":"任务 "+task;
  el("scope").textContent=scope+"  ·  "+fmt(dist[2].episodes)+" 局  ·  "+fmt(dist[2].decisions)+" 个有效动作"+(reward?"  ·  "+reward:"");
  const max=Math.ceil(10*Math.max(...dist.flatMap(r=>r.probs)))/10;
  el("range").textContent="统一刻度  0 – "+pct(max,0);
  table("bars",["动作",...dist.map((r,i)=>dot(i)+"<span>"+fmt(r.decisions)+" 次</span>")],
    names.map((name,j)=>[name,...dist.map((r,i)=>bar(r.probs[j],i,max,2))]));
  el("mix").textContent="混合样本中 Half 占 "+pct(dist[0].decisions/dist[2].decisions)+"，High 占 "+pct(dist[1].decisions/dist[2].decisions)+"。";
  el("method").textContent="固定任务、时间步和槽位。"+methods[mode][1]+(mode==="knn"?"":"。每组至少 "+min+" 条记录。");
  if(d.missing_masks) el("method").textContent+=" 其中 "+fmt(d.missing_masks)+" 局缺少可用动作记录，仅在缺失组内比较。";
  table("metrics",["来源","覆盖决策数","覆盖率","平均 P₁","平均 P₂","熵 (bit)","主动作占优","双峰候选"],
    d.conditions[mode].map((r,i)=>[dot(i),fmt(r.covered),pct(r.coverage,2),pct(r.mean_p1),pct(r.mean_p2),
    r.entropy_bits==null?"—":r.entropy_bits.toFixed(3),pct(r.dominant),"<strong>"+pct(r.two_candidates,2)+"</strong>"]));
  const [a,b,c,e]=d.pairs;
  const pair=(n,diff)=>n?fmt(n)+" 对决策中有 "+fmt(diff)+" 对动作不同（"+pct(diff/n,2)+"）":"没有匹配的决策";
  el("pair").textContent="在相同种子、槽位、时间步和局部历史下，"+pair(a,b)+"。进一步匹配 RTG 后，"+pair(c,e)+"。";
  const key=mode==="knn"?"history":mode;
  const ex=(task==="all"?tasks:[task]).flatMap(t=>data[t].examples[key]).sort((a,b)=>b.n-a.n).slice(0,5);
  el("exampleTitle").textContent=methods[key][0]+"完全相同的分歧示例"+(ex.length?"（按样本量排列）":" · 没有达到门槛的样本");
  if(ex.length) table("examples",["任务","步","槽位","示例种子","样本数","Half","High","混合"],
    ex.map(r=>[r.task,r.step,r.slot,r.example_seed,fmt(r.n),...r.counts.map(actions),actions(r.counts[0].map((v,i)=>v+r.counts[1][i]))]));
  else el("examples").innerHTML="";
  el("comparison").hidden=tasks.length===1;
  el("order").textContent=methods[mode][0]+" · 按混合后的双峰候选占比降序排列。点击任务编号查看明细。";
  const rates=t=>data[t].conditions[mode].map(r=>r.two_candidates);
  const sorted=[...tasks].sort((a,b)=>(rates(b)[2]??-1)-(rates(a)[2]??-1));
  const upper=Math.max(0.1,Math.ceil(10*Math.max(...tasks.flatMap(rates)))/10);
  table("tasks",["任务",...tiers.map((_,i)=>dot(i)),"混合覆盖率","混合有效动作"],
    sorted.map(t=>['<button data-task="'+t+'">'+t+'</button>',...rates(t).map((v,i)=>bar(v,i,upper,2)),
      pct(data[t].conditions[mode][2].coverage,2),fmt(data[t].distribution[2].decisions)]));
}
el("task").onchange=el("mode").onchange=render;
el("tasks").onclick=ev=>{if(ev.target.dataset.task){el("task").value=ev.target.dataset.task;render();window.scrollTo(0,0);el("task").focus()}};
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
