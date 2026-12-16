"""Regression checks for adapting task JSON to the official TABX submodule."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compare_ablation import load_episodes, tables
from eval_1206 import ABLATION_SEEDS, ablation_protocol
from src.tabx_maicc.ablation import check_baseline_metadata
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
            full["tasks"][-1] = {"task": "23", "seeds": ABLATION_SEEDS}
            path.write_text(json.dumps(full))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                ablation_protocol(root)
            full["tasks"][-1] = {"task": "5110", "seeds": ABLATION_SEEDS[::-1]}
            path.write_text(json.dumps(full))
            with self.assertRaisesRegex(ValueError, "seeds 101–120 in order"):
                ablation_protocol(root)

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


if __name__ == "__main__":
    unittest.main()
