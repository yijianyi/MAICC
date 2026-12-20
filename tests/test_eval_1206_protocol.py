"""Pin the original 1206 splits, task order and evaluation seeds independently of the model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from eval_1206 import protocol


TASKS = (
    "23 25 130 147 173 208 329 357 373 382 383 396 403 419 426 "
    "492 520 523 651 657 1340 2583 2619 3068 4303 4714 5030 5110 5869 6481"
).split()
REVISION = "f218a29009d53059cccb0c44ce358ef2ccc3d249"


def split(tasks, seed):
    return {"episodes_per_task": {task: 1 for task in tasks},
            "episodes": [f"h5/{task}/half/coach/seed-{seed}" for task in tasks]}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.splits = {"train": split(TASKS, 500), "validation": split(TASKS, 600)}

    def plan(self, mode="full"):
        for name, value in self.splits.items():
            (self.run / f"{name}_split.json").write_text(json.dumps(value), encoding="utf-8")
        return protocol(self.run, mode, REVISION)

    def test_full_has_original_order_and_600_episodes(self):
        self.splits["train"] = split(TASKS[::-1], 500)
        self.splits["validation"] = split(TASKS[5:] + TASKS[:5], 600)
        plan = self.plan()
        expected = [{"task": task, "seeds": list(range(101, 121))} for task in TASKS]
        self.assertEqual(plan, {"tabx_revision": REVISION, "physics": "default", "tasks": expected})
        self.assertEqual(sum(len(case["seeds"]) for case in plan["tasks"]), 600)

    def test_full_rejects_substitution_even_with_30_tasks(self):
        for other in ("275", "9999"):
            with self.subTest(replacement=other):
                self.splits["train"] = split([other if t == "130" else t for t in TASKS], 500)
                with self.assertRaisesRegex(SystemExit, f"train.*130.*{other}"):
                    self.plan()

    def test_full_requires_both_splits_to_match(self):
        for name in ("train", "validation"):
            with self.subTest(split=name):
                self.splits[name] = split(TASKS[1:], 500)
                with self.assertRaisesRegex(SystemExit, f"{name}.*23"):
                    self.plan()
                self.splits[name] = split(TASKS, 500)
        self.splits["validation"] = split([*TASKS, "647"], 600)
        with self.assertRaisesRegex(SystemExit, "validation.*647"):
            self.plan()

    def test_full_requires_positive_integer_counts(self):
        for count in (0, -1, True, 1.0, "1"):
            with self.subTest(count=count):
                self.splits["validation"]["episodes_per_task"]["130"] = count
                with self.assertRaisesRegex(SystemExit, "validation.*130"):
                    self.plan()

    def test_full_cross_checks_actual_episode_keys_against_summary(self):
        self.splits["train"]["episodes_per_task"]["130"] = 2
        with self.assertRaisesRegex(SystemExit, "train.*episodes_per_task.*130"):
            self.plan()
        self.splits["train"]["episodes"].append("h5/130/high/coach/seed-500")
        self.assertEqual(len(self.plan()["tasks"]), 30)
        self.splits["validation"]["episodes"][0] = "h5/647/high/coach/seed-600"
        with self.assertRaisesRegex(SystemExit, "validation.*23.*647"):
            self.plan()
        self.splits["validation"]["episodes"][0] = "h5/23/half/coach/not-a-seed"
        with self.assertRaisesRegex(SystemExit, "validation.*HDF5"):
            self.plan()

    def test_smoke_needs_only_task_23_and_four_seeds(self):
        self.splits["train"] = split(["23"], 500)
        self.assertEqual(self.plan("smoke")["tasks"], [{"task": "23", "seeds": [121, 122, 123, 124]}])
        self.splits["train"] = split(["130"], 500)
        with self.assertRaisesRegex(SystemExit, "23"):
            self.plan("smoke")

    def test_heldout_uses_40_unseen_episodes(self):
        expected = [{"task": task, "seeds": list(range(101, 121))} for task in ("275", "647")]
        self.assertEqual(self.plan("heldout")["tasks"], expected)
        for name, task in (("train", "275"), ("validation", "647")):
            with self.subTest(split=name):
                self.splits[name] = split([task], 500)
                with self.assertRaisesRegex(SystemExit, task):
                    self.plan("heldout")
                self.splits[name] = split(TASKS, 500)

    def test_all_modes_reject_seed_overlap_in_either_split(self):
        for mode, seed in (("full", 101), ("heldout", 120), ("smoke", 124)):
            for name in ("train", "validation"):
                with self.subTest(mode=mode, split=name):
                    self.splits[name] = split(TASKS, seed)
                    with self.assertRaisesRegex(SystemExit, f"重叠.*{seed}"):
                        self.plan(mode)
                    self.splits[name] = split(TASKS, 500)

    def test_reject_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "Unknown evaluation mode"):
            self.plan("unknown")
