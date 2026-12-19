"""Regression checks for adapting task JSON to the official TABX submodule."""

import csv
from dataclasses import asdict
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from compare_ablation import RTG_PAIRS, load_episodes, load_runs, main as compare, tables
from eval_1206 import ABLATION_SEEDS, ablation_protocol, report, rtg_ablation_protocol
from src.tabx_maicc.ablation import (
    EVAL_VARIANTS, RTG_EVAL_TASKS, RTG_TRAIN_VERSION, check_baseline_metadata, get_rtg_targets, rtg_metadata,
)
from src.tabx_maicc.data import digest
from src.tabx_maicc.evaluate import MAICC_ROOT, TABXRollout, load_protocol, summarize, tabx_source


REPO = MAICC_ROOT / "TABX"
REVISION = "f218a29009d53059cccb0c44ce358ef2ccc3d249"


@unittest.skipUnless(find_spec("jax") and find_spec("flax") and (REPO / ".git").exists(),
                     "requires JAX, Flax and the initialized TABX submodule")
class TABXTaskBankTest(unittest.TestCase):
    def test_missing_checkout_and_other_protocol_revision(self):
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "submodule update"):
                tabx_source(Path(temp), REVISION)
        with self.assertRaisesRegex(ValueError, "Validation protocol requires"):
            tabx_source(REPO, "70a97a1d4ad7ab108a2961df79058acdd676951d")

    def test_select_task_and_pad_void_zone(self):
        scenario = {
            "positions": [[0.0, 0.0], [20.0, 20.0]], "teams": [[0], [1]], "unit_ids": [[1], [1]],
            "is_alive": [[True], [True]], "is_disabled": [[False], [False]], "attack_types": [[0], [0]],
            "pos_min": [[-40.0, -40.0]] * 2, "pos_max": [[40.0, 40.0]] * 2,
        }
        for field in ("rotations", "body_weights", "body_radiuss", "healths", "attack_damages",
                      "attack_ranges", "attack_cooldowns", "sight_angles", "speeds"):
            scenario[field] = [[1.0], [1.0]]
        zones = {"n_zone": 0, "zone_type": [], "position": [], "axes": [], "effect_value": []}
        bank = {
            "schema_version": "1.0",
            "manifest": {"schema": {"max_n_ally": 10, "max_n_enemy": 10, "max_n_zone": 10}},
            "tasks": [{"task_id": "unused"}, {"task_id": "42", "scenario": scenario, "zone_scenario": zones}],
        }
        protocol = {"tabx_revision": REVISION, "physics": "default",
                    "tasks": [{"task": "42", "seeds": [101, 102, 103, 104]}]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tasks.json"
            path.write_text(json.dumps(bank))
            rollout = TABXRollout(REPO, path, protocol, (10, 378, 8), 512)
        self.assertEqual(set(rollout.params), {"42"})
        loaded = rollout.params["42"]
        np.testing.assert_array_equal(np.asarray(loaded["scenario"].is_disabled).ravel(),
                                      [False, *([True] * 9), False, *([True] * 9)])
        self.assertEqual(loaded["zone_scenario"].position.shape, (10, 2))
        self.assertTrue(np.all(np.asarray(loaded["zone_scenario"].zone_type) == 0))
        self.assertEqual(rollout.provenance["revision"], REVISION)
        self.assertEqual(Path(rollout.provenance["environment_module"]), REPO / "src/tabx/tabx.py")
        self.assertEqual(rollout.enemy_policy, "medium")
        self.assertEqual(set(rollout.provenance["heuristic_presets"]), {"medium"})


class TABXEvaluationProtocolTest(unittest.TestCase):
    def test_protocol_preserves_ordered_seed_groups(self):
        protocol = {"tabx_revision": REVISION, "physics": "default",
                    "tasks": [{"task": 42, "seeds": [103, 101, 104, 102]}]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "eval.json"
            path.write_text(json.dumps(protocol))
            self.assertEqual(load_protocol(path)["tasks"], [{"task": "42", "seeds": [103, 101, 104, 102]}])
            with self.assertRaisesRegex(ValueError, "Invalid or duplicate evaluation task"):
                protocol["tasks"].append({"task": "42", "seeds": [101]})
                path.write_text(json.dumps(protocol))
                load_protocol(path)

    def test_summary_counts_terminal_wins_at_timeout(self):
        rows = [{"task": "42", "win": True, "timeout": True},
                {"task": "42", "win": False, "timeout": False},
                {"task": "11", "win": True, "timeout": False}]
        self.assertEqual(summarize(rows), {
            "wins": 2, "episodes": 3, "win_rate": 2 / 3,
            "by_task": {"42": {"wins": 1, "episodes": 2, "win_rate": .5},
                        "11": {"wins": 1, "episodes": 1, "win_rate": 1}},
        })

    def test_ablation_protocol_preserves_baseline_order_and_seeds(self):
        selected = [{"task": task, "seeds": ABLATION_SEEDS} for task in ("23", "130", "208", "657", "4303", "5110")]
        full = {"tabx_revision": REVISION, "physics": "default",
                "tasks": [selected[0], {"task": "42", "seeds": [101]}, *selected[1:]]}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "seed-0"
            run.mkdir()
            path = run / "eval_protocol.json"
            path.write_text(json.dumps(full))
            plan = ablation_protocol(root)
            self.assertEqual(plan, {**full, "tasks": selected})
            dynamic = rtg_ablation_protocol(root)
            self.assertEqual(dynamic, {**full, "tasks": [*selected[:2], *selected[3:]]})
            self.assertEqual(tuple(case["task"] for case in dynamic["tasks"]), RTG_EVAL_TASKS)
            path.write_text(json.dumps({**full, "tasks": selected[::-1]}))
            with self.assertRaisesRegex(ValueError, "task order"):
                rtg_ablation_protocol(root)
            path.write_text(json.dumps({**full, "tasks": [*selected[:2], *selected[3:]]}))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                rtg_ablation_protocol(root)
            full["tasks"][-1] = {"task": "23", "seeds": ABLATION_SEEDS}
            path.write_text(json.dumps(full))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                ablation_protocol(root)
            full["tasks"][-1] = {"task": "5110", "seeds": ABLATION_SEEDS[::-1]}
            path.write_text(json.dumps(full))
            with self.assertRaisesRegex(ValueError, "seeds 101–120 in order"):
                ablation_protocol(root)

    def test_rtg_map_requires_known_tasks_and_training_version(self):
        expected = {"23": 1.617, "130": 1.864, "208": 2.0, "657": 1.258, "4303": 1.71, "5110": 1.436}
        plan = {"tasks": [{"task": int(task)} for task in expected]}
        for variant in ("C-RTG", "E-RTG"):
            targets = get_rtg_targets(variant, plan, RTG_TRAIN_VERSION)
            self.assertEqual(targets, expected)
            self.assertEqual(rtg_metadata(variant, targets, 2.)["rtg_targets_version"], digest(expected))
            with self.assertRaisesRegex(ValueError, "training dataset"):
                get_rtg_targets(variant, plan, "other")
            with self.assertRaisesRegex(ValueError, "Missing High-win P75 RTG for task 42"):
                get_rtg_targets(variant, {"tasks": [{"task": "42"}]}, RTG_TRAIN_VERSION)
        for variant in "ABCDE":
            self.assertIsNone(get_rtg_targets(variant, plan, "other"))

    def test_ablation_pairing_and_action_traces(self):
        plan = {"tasks": [{"task": "23", "seeds": ABLATION_SEEDS}]}
        original = [dict(task="23", seed=seed, task_episode=number, win=number == 1,
                         timeout=number == 1, episode_length=9, online_hit_ratio=0,
                         action_trace_sha256=str(seed), **{"return": 0.5})
                    for number, seed in enumerate(ABLATION_SEEDS, 1)]
        changed = [{**row, "win": row["task_episode"] in (2, 3), "return": 0.75} for row in original]
        with TemporaryDirectory() as temp:
            run = Path(temp)
            path = run / "episodes.jsonl"
            path.write_text("\n".join(map(json.dumps, original)))
            baseline = load_episodes(run, plan)
            path.write_text("\n".join(map(json.dumps, changed)))
            comparison = load_episodes(run, plan)
            overall, _, by_episode, paired = tables(plan, {"A": baseline, "B": comparison})
            self.assertEqual(overall[0]["wins"], 1)
            self.assertEqual(by_episode[1]["cumulative_win_rate"], 0.5)
            self.assertEqual((paired[0]["wins_gained"], paired[0]["wins_lost"], paired[0]["net_wins"]), (2, 1, 1))
            self.assertEqual(paired[0]["return_delta"], 0.25)
            self.assertEqual(paired[0]["early_trace_matches"], 2)
            for rows in (changed[::-1], changed[:-1], changed[:-1] + [changed[-2]],
                         [{**changed[0], "task_episode": 2}, *changed[1:]]):
                path.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaisesRegex(ValueError, "task/seed/task_episode"):
                    load_episodes(run, plan)

    def test_ablation_validates_provenance_from_legacy_and_hashed_baselines(self):
        baseline = dict(checkpoint="checkpoint.pt", optimizer_step=126563, config={"k": 2},
                        schema=[10, 378, 8], train_version="train", action_labels="behavior",
                        index_version="index", enemy_policy="medium", task_bank_sha256="bank",
                        tabx_revision=REVISION)
        candidate = dict(baseline, checkpoint_sha256="weights")
        check_baseline_metadata(baseline, candidate)
        with self.assertRaisesRegex(ValueError, "index_version"):
            check_baseline_metadata(baseline, dict(candidate, index_version="other"))
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            check_baseline_metadata(dict(baseline, checkpoint_sha256="other"), candidate)


class TABXRTGComparisonTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.baseline = self.root / "A"
        self.baseline.mkdir()
        base = dict(mode="evaluation", checkpoint="dt.pt", optimizer_step=126563, config={"max_return": 2.0},
                    schema=[10, 378, 8], train_version=RTG_TRAIN_VERSION, action_labels="behavior",
                    index_version="index", enemy_policy="medium", task_bank_sha256="bank", tabx_revision=REVISION)
        original = dict(tabx_revision=REVISION, physics="default", tasks=[
            dict(task=task, seeds=ABLATION_SEEDS) for task in ("23", "130", "208", "657", "4303", "5110")])
        (self.baseline / "run.json").write_text(json.dumps(base))
        (self.baseline / "eval_protocol.json").write_text(json.dumps(original))
        self.plan = rtg_ablation_protocol(self.baseline)
        self.runs = []
        for variant in ("C", "E", "C-RTG", "E-RTG"):
            run = self.root / variant
            run.mkdir()
            self.runs.append(run)
            dynamic = variant.endswith("-RTG")
            plan = self.plan if dynamic else original
            settings = asdict(EVAL_VARIANTS[variant])
            meta = dict(base, eval_variant=variant, **settings, checkpoint_sha256="weights")
            if dynamic:
                targets = get_rtg_targets(variant, plan, RTG_TRAIN_VERSION)
                meta.update(rtg_metadata(variant, targets, 2.0))
            (run / "run.json").write_text(json.dumps(meta))
            (run / "eval_protocol.json").write_text(json.dumps(plan))
            rows = []
            for case in plan["tasks"]:
                task = case["task"]
                for number, seed in enumerate(case["seeds"], 1):
                    win = number in ((2, 3) if dynamic else (1,))
                    row = dict(task=task, seed=seed, task_episode=number, eval_variant=variant, **settings,
                               checkpoint="dt.pt", optimizer_step=126563, enemy_policy="medium", index_version="index",
                               sampling_probability=0., online_memory_size=0, online_hits=0, online_inserted=False,
                               offline_hits=0, retrieved_count=0, online_hit_ratio=None,
                               action_trace_sha256=f"{seed}-{win}", win=win, timeout=number == 2,
                               episode_length=10, **{"return": float(win)})
                    if dynamic:
                        row.update(initial_rtg=targets[task], rtg_mode="high_win_p75", rtg_reference_variant=variant[0])
                    rows.append(row)
            (run / "episodes.jsonl").write_text("\n".join(map(json.dumps, rows)))
            if dynamic:
                summary = dict(eval_variant=variant, episodes=len(rows), wins=sum(r["win"] for r in rows),
                               rtg=meta["rtg"], rtg_targets_version=meta["rtg_targets_version"])
                (run / "eval_summary.json").write_text(json.dumps(summary))

    def test_rtg_comparison_pairs_and_exports_only_matched_tasks(self):
        plan, runs = load_runs(self.baseline, self.runs, rtg=True)
        self.assertEqual(plan, self.plan)
        self.assertEqual(set(runs), {"C", "E", "C-RTG", "E-RTG"})
        for rows in runs.values():
            self.assertEqual(len(rows), 100)
            self.assertNotIn(("208", 101), rows)
        self.assertEqual(runs["C"]["657", 101]["initial_rtg"], 2.0)
        self.assertEqual(runs["C-RTG"]["657", 101]["initial_rtg"], 1.258)
        overall, _, by_episode, paired = tables(plan, runs, RTG_PAIRS)
        self.assertEqual(len(by_episode), 80)
        self.assertEqual([(r["reference"], r["variant"]) for r in paired],
                         [("C", "C-RTG"), ("E", "E-RTG"), ("E", "C"), ("E-RTG", "C-RTG")])
        dynamic = next(row for row in overall if row["variant"] == "C-RTG")
        self.assertEqual((dynamic["timeout_wins"], dynamic["early_wins"]), (5, 5))
        self.assertEqual((paired[0]["wins_gained"], paired[0]["wins_lost"]), (10, 5))
        self.assertEqual((paired[0]["trace_matches"], paired[0]["trace_match_rate"]), (85, .85))

        output = self.root / "comparison"
        argv = ["compare", "--rtg", "--baseline", str(self.baseline), "--runs", *map(str, self.runs),
                "--output", str(output)]
        with patch("sys.argv", argv), patch("compare_ablation.plots"):
            compare()
        for name, count in (("overall", 4), ("by_task", 5), ("by_episode", 80), ("paired_comparison", 4),
                            ("paired_episodes", 400), ("without_657", 4)):
            with (output / f"{name}.csv").open(encoding="utf-8-sig") as stream:
                data = list(csv.DictReader(stream))
            self.assertEqual(len(data), count)
            if name == "by_task":
                self.assertEqual(list(data[0]), ["task", *runs])
            if name == "without_657":
                self.assertEqual({r["episodes"] for r in data}, {"80"})

    def test_rtg_comparison_rejects_incomplete_or_mismatched_runs(self):
        with self.assertRaisesRegex(ValueError, "requires C, E, C-RTG and E-RTG"):
            load_runs(self.baseline, self.runs[:-1], rtg=True)
        path = self.root / "C-RTG" / "run.json"
        meta = json.loads(path.read_text())
        for field, value in (("rtg", dict(meta["rtg"], targets={"657": 2.})),
                             ("rtg_targets_version", "other"), ("checkpoint_sha256", "other")):
            path.write_text(json.dumps({**meta, field: value}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_runs(self.baseline, self.runs, rtg=True)
        path.write_text(json.dumps(meta))
        path = self.root / "C" / "episodes.jsonl"
        rows = path.read_text().splitlines()
        # Missing or duplicate records for 208 must fail even though it is excluded from scoring.
        for replacement in ([], [rows[40]]):
            path.write_text("\n".join(rows[:41] + replacement + rows[42:]))
            with self.assertRaisesRegex(ValueError, "task/seed/task_episode"):
                load_runs(self.baseline, self.runs, rtg=True)

    def test_report_and_comparison_check_each_rtg_episode(self):
        run = self.root / "E-RTG"
        report(run, self.plan, "E-RTG")
        with (run / "metrics.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual([r["initial_rtg"] for r in csv.DictReader(stream)],
                             ["", "1.617", "1.864", "1.258", "1.71", "1.436"])
        path = run / "episodes.jsonl"
        rows = path.read_text().splitlines()
        for field, value in (("initial_rtg", None), ("initial_rtg", 2.), ("rtg_mode", "fixed_max_return"),
                             ("rtg_reference_variant", "C"), ("eval_variant", "E")):
            changed = {**json.loads(rows[0]), field: value}
            if value is None:
                del changed[field]
            path.write_text("\n".join([json.dumps(changed), *rows[1:]]))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                load_runs(self.baseline, self.runs, rtg=True)
            with self.assertRaisesRegex(ValueError, field):
                report(run, self.plan, "E-RTG")


if __name__ == "__main__":
    unittest.main()
