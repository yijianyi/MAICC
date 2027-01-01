"""Synthetic TABX training records for the standalone action report."""

import csv
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from tools import tabx_action_stats as stats


def make_run(root, tasks=("130", "23")):
    """Two seeds per tier. A longer Half episode gives mixed weights of 2:1."""
    run = root / "run"
    run.mkdir()
    split = {"records": {}, "episodes": [], "episodes_per_task": {}, "buckets": {}}
    for task in tasks:
        split["episodes_per_task"][task] = 4
        for tier in ("half", "high"):
            half = tier == "half"
            length = 2 if half else 1
            seeds = [7, 2] if half else [2, 7]
            path = root / "train" / task / tier / "data.h5"
            path.parent.mkdir(parents=True)
            meta = {"task_id": task, "tier": tier, "checkpoint_hash": tier}
            with h5py.File(path, "w") as f:
                f.attrs["schema_version"] = "tabx-hdf5-2"
                f.attrs["metadata"] = json.dumps(meta)
                f["episodes/seed"] = seeds
                f["episodes/length"] = [length] * 2
                f["episodes/frame_offsets"] = np.arange(3) * (length + 1)
                f["episodes/step_offsets"] = np.arange(3) * length
                nf, ns = (length + 1) * 2, length * 2
                obs = np.zeros((nf, 10, 378), dtype=np.float32)
                for i, seed in enumerate(seeds):
                    obs[i * (length + 1), 4, 0] = seed
                    obs[(i + 1) * (length + 1) - 1] = 999
                f["frames/obs"] = obs
                if task == "130":
                    f["frames/avail_actions"] = np.ones((nf, 10, 8), dtype=np.uint8)
                for name, slots in (("alive", [1, 4]), ("present", [4, 9])):
                    mask = np.zeros((nf, 10), dtype=np.uint8)
                    mask[:, slots] = 1
                    f["frames/" + name] = mask
                actions = np.full((ns, 10, 1), 99, dtype=np.int64)
                actions[:, 4] = 0 if half or task != "130" else 5
                f["transitions/actions"] = actions
                f["transitions/reward"] = np.full((ns, 1), 1.0, dtype=np.float32)
            digest = sha256(path.read_bytes()).hexdigest()
            info = {"sha256": digest, "bytes": path.stat().st_size}
            prefix = f"h5/{task}/{tier}/{tier}/"
            split["records"][prefix + digest] = {"path": str(path), "files": {"shard": info}}
            split["episodes"].extend(prefix + f"seed-{s}" for s in seeds)
            manifest = {"metadata": meta, "shards": [{"path": path.name, **info}]}
            (path.parent / "manifest.json").write_text(json.dumps(manifest))
    split["buckets"]["1-128"] = {"actions": 6 * len(tasks)}
    (run / "train_split.json").write_text(json.dumps(split))
    (run / "run.json").write_text(json.dumps({"action_labels": "behavior", "config": {"episode_limit": 512}}))
    return run


def rows(folder, name):
    with (folder / name).open(newline="") as f:
        return list(csv.DictReader(f))


class ActionStatsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = make_run(self.root)
        self.out = self.root / "out"

    def cli(self, *options):
        return subprocess.run(
            [sys.executable, stats.__file__, "--output", self.out, "--min-count", "2", *options],
            text=True,
            capture_output=True,
            check=False,
            cwd=self.root,
        )

    def test_run_checks_offsets_pooling_and_prefix(self):
        p = self.cli("--run-dir", self.run_dir, "--expect-tasks", "2")
        self.assertEqual(p.returncode, 0, p.stderr)
        dist = {(r["task"], r["tier"]): r for r in rows(self.out, "distribution.csv")}
        self.assertEqual(dist["all", "mixed"]["decisions"], "12")
        self.assertEqual(dist["130", "high"]["turn_right"], "2")
        self.assertAlmostEqual(float(dist["130", "mixed"]["p_up"]), 2 / 3)
        self.assertAlmostEqual(float(dist["all", "mixed"]["p_up"]), 10 / 12)
        steps = rows(self.out, "slot_step.csv")
        self.assertEqual({r["slot"] for r in steps}, {"5"})
        first = next(r for r in steps if r["task"] == "130" and r["step"] == "1")
        self.assertEqual(first["paired_history"], "2")
        self.assertEqual(first["different_history"], "2")
        self.assertEqual(first["paired_history_rtg"], "0")
        cond = {(r["task"], r["condition"], r["tier"]): r for r in rows(self.out, "conditional.csv")}
        # At step 2 the two Half observations coincide but their prefixes still
        # differ. Only the four labels at step 1 have enough history support.
        self.assertEqual(cond["130", "history", "mixed"]["two_candidates"], "1.0")
        self.assertEqual(cond["130", "history", "mixed"]["covered"], "4")
        self.assertEqual(cond["130", "obs", "mixed"]["two_candidates"], str(4 / 6))
        self.assertEqual(cond["130", "knn", "mixed"]["dominant"], "")
        self.assertEqual(cond["all", "history", "mixed"]["two_candidates"], "0.5")
        self.assertIn("训练动作分布", (self.out / "report.html").read_text(encoding="utf-8"))

    def test_manifest_subset_and_checks_before_publishing(self):
        args = ["--train-records", self.root / "train", "--tasks", "130"]
        self.assertNotEqual(self.cli(*args, "--expect-tasks", "30").returncode, 0)
        self.assertFalse(self.out.exists())
        p = self.cli(*args)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual({r["task"] for r in rows(self.out, "distribution.csv")}, {"all", "130"})
        self.assertNotEqual(self.cli(*args).returncode, 0)

    def test_mismatched_training_split_is_rejected(self):
        path = self.run_dir / "train_split.json"
        path.write_text(path.read_text().replace("seed-7", "seed-77"))
        p = self.cli("--run-dir", self.run_dir)
        self.assertIn("Episode IDs disagree", p.stderr)
        self.assertFalse(self.out.exists())

    def test_knn_holds_out_both_tiers_and_uses_distinct_seeds(self):
        metrics = [stats.Conditional() for _ in range(3)]
        # Each seed emits its own label in both tiers. The two other seeds
        # must get one vote each, regardless of their distance.
        x = np.repeat([0.0, 0.1, 100.0], 2)[:, None]
        stats.neighbors(
            metrics,
            np.zeros(6),
            x,
            np.arange(6),
            np.repeat([0, 1, 2], 2),
            np.ones(1),
            2,
            np.random.default_rng(42),
        )
        self.assertEqual([m.covered for m in metrics], [3, 3, 6])
        self.assertEqual([m.two for m in metrics], [3, 3, 6])
        self.assertEqual(metrics[2].summary(True)["mean_p2"], 0.5)


if __name__ == "__main__":
    unittest.main()
