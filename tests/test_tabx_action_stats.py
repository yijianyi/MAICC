"""Synthetic TABX training records for the standalone action report."""

import csv
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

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
        self.assertEqual(cond["130", "history", "half"]["source_mi_bits"], "")
        self.assertEqual(cond["130", "history", "mixed"]["source_mi_bits"], "1.0")
        self.assertEqual(cond["all", "history", "mixed"]["mean_effective_actions"], "1.5")
        joint = {(r["task"], r["condition"], r["tier"]): r for r in rows(self.out, "joint_conditional.csv")}
        self.assertEqual(joint["all", "history", "mixed"]["total"], "12")
        self.assertEqual(joint["all", "history", "mixed"]["source_mi_bits"], "0.5")
        self.assertEqual(joint["130", "history_rtg", "mixed"]["entropy_bits"], "")
        self.assertEqual(joint["130", "obs", "mixed"]["both_sources"], "4")
        self.assertAlmostEqual(float(joint["130", "obs", "mixed"]["source_mi_bits"]), 2 / 3)
        self.assertEqual(joint["130", "obs", "mixed"]["source_mi_overlap_bits"], "1.0")
        self.assertEqual(joint["130", "obs", "half"]["source_mi_bits"], "0.0")
        patterns = [r for r in rows(self.out, "joint_distribution.csv") if r["task"] == "130"]
        ups = {r["period"]: r for r in patterns if r["actions"] == "-|-|-|-|up|-|-|-|-|-"}
        self.assertAlmostEqual(float(ups["all"]["p_mixed"]), 2 / 3)
        self.assertEqual(ups["opening"]["p_mixed"], "0.5")
        self.assertTrue(
            all(r["step"] == "1" for r in rows(self.out, "joint_groups.csv") if r["condition"] == "history")
        )
        html = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("训练动作分布", html)
        self.assertIn("联合动作分布", html)
        self.assertNotIn("__DATA__", html)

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

    def test_knn_information_uses_sources_of_selected_neighbors(self):
        metrics = [stats.Conditional() for _ in range(3)]
        ids = np.array([0, 2, 5, 7])
        stats.neighbors(
            metrics, np.zeros(4), np.zeros((4, 1)), ids, ids % 2, np.ones(1), 3, np.random.default_rng(1)
        )
        # Neither tier alone reaches k. Each mixed query sees two of one source
        # and one of the other, and can predict the label perfectly given Z.
        self.assertEqual([m.covered for m in metrics], [0, 0, 4])
        mixed = metrics[2].summary(True)
        self.assertEqual(mixed["both_sources"], 4)
        self.assertAlmostEqual(mixed["entropy_given_source_bits"], 0)
        self.assertAlmostEqual(mixed["source_mi_bits"], np.log2(3) - 2 / 3)

    def test_mi_weights_mixed_groups_before_tier_filters(self):
        # Unequal sources, equal noisy sources, a Half-only group, and a group
        # below the mixed threshold. The first group contributes all the MI.
        sources = np.array([[[3, 0], [0, 1]], [[2, 2], [2, 2]], [[0, 4], [0, 0]], [[1, 0], [0, 1]]])
        metric = stats.Conditional()
        metric.add(sources.sum(axis=1), 4, sources=sources)
        row = metric.summary(False)
        h = 2 - 0.75 * np.log2(3)
        self.assertEqual((row["total"], row["covered"], row["both_sources"]), (18, 16, 12))
        self.assertAlmostEqual(row["entropy_bits"], (4 * h + 8) / 16)
        self.assertAlmostEqual(row["entropy_given_source_bits"], 0.5)
        self.assertAlmostEqual(row["source_mi_bits"], h / 4)
        self.assertAlmostEqual(row["source_mi_overlap_bits"], h / 3)
        self.assertAlmostEqual(row["mean_effective_actions"], (4 * 2**h + 16 + 4) / 16)
        self.assertAlmostEqual(row["perplexity"], 2 ** row["entropy_bits"])

    def test_joint_keeps_slots_and_team_prefix_without_leaking_current_labels(self):
        # At t=1 five units all move left or all turn left, and slot 10 idles.
        # At t=2 only slot 10 remains. The two teams have distinct histories
        # even though the remaining agent has the same observation and past.
        episodes = []
        for tier in [0, 1, 0, 1]:
            a = np.full((3, 10), -1, dtype=np.int8)
            a[0, :5] = 2 if tier == 0 else 6
            a[0, 9] = 7
            a[1, 9] = tier
            episodes.append(
                stats.Episode(a, None, np.zeros((1, 378)), np.zeros(a.shape, dtype=int), np.array([tier, 0, 0]))
            )
        raw, cases = StringIO(), StringIO()
        _, result = stats.analyze(
            "173",
            [3, 7],
            episodes,
            np.ones(378),
            SimpleNamespace(neighbors=0, min_count=2),
            csv.writer(StringIO()),
            csv.writer(raw),
            csv.writer(cases),
        )
        half, high, mixed = result["joint"]["history"]
        self.assertEqual([r["total"] for r in (half, high, mixed)], [4, 4, 8])  # empty step excluded
        self.assertEqual(half["entropy_bits"], 0)
        self.assertEqual(high["independent_support_mass"], 1)
        self.assertEqual(mixed["both_sources"], 4)
        self.assertEqual(mixed["source_mi_bits"], 0.5)
        self.assertEqual(mixed["mean_effective_actions"], 1.5)
        self.assertEqual(mixed["independent_support_mass"], (2 / 32 + 1) / 2)
        self.assertEqual(result["joint_examples"]["history"][0]["mass"], 2 / 32)
        self.assertEqual(result["joint"]["obs"][2]["source_mi_bits"], 1)
        self.assertEqual(result["joint"]["history_rtg"][2]["source_mi_bits"], 0)
        self.assertEqual(result["conditions"]["history"][2]["entropy_bits"], 6 / 7)
        self.assertIn("left|left|left|left|left|-|-|-|-|idle", raw.getvalue())
        self.assertNotIn("-|-|-|-|-|-|-|-|-|-", raw.getvalue())
        groups = list(csv.reader(StringIO(cases.getvalue())))
        opening = [r for r in groups if r[1:3] == ["history", "1"]]
        self.assertEqual(len(opening), 2)
        self.assertEqual(len({r[3] for r in opening}), 1)
        self.assertEqual([r[-1] for r in opening], ["0.5", "0.5"])

    def test_joint_separates_live_sets_and_legal_masks(self):
        episodes = []
        for slot, mask, label in [(0, 255, 0), (1, 255, 1), (0, 255, 0), (0, 127, 1)]:
            actions = np.full((1, 10), -1, dtype=np.int8)
            actions[0, slot] = label
            episodes.append(
                stats.Episode(
                    actions,
                    np.full((1, 10), mask),
                    np.zeros((1, 378)),
                    np.zeros((1, 10), dtype=int),
                    np.zeros(1),
                )
            )
        _, result = stats.analyze(
            "23",
            [12, 13],
            episodes,
            np.ones(378),
            SimpleNamespace(neighbors=0, min_count=2),
            *(csv.writer(StringIO()) for _ in range(3)),
        )
        mixed = result["joint"]["obs"][2]
        self.assertEqual((mixed["total"], mixed["covered"], mixed["both_sources"]), (4, 2, 0))
        self.assertEqual(mixed["source_mi_bits"], 0)
        self.assertIsNone(mixed["source_mi_overlap_bits"])


if __name__ == "__main__":
    unittest.main()
