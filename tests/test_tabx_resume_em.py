"""EM continuation, including pre-RNG checkpoints and the transition into DT."""

from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml

from src.tabx_maicc import __main__ as entry
from test_tabx_h5_records import collection
from test_tabx_reward_integration import CONFIG, tag


def parse(*options):
    with patch.object(sys, "argv", ["tabx_maicc", *map(str, options)]):
        return entry.arguments()


class ResumeArgumentsTest(unittest.TestCase):
    def test_requires_em_target_and_one_checkpoint_source(self):
        flags = ("--train-records", "train", "--validation-records", "val", "--resume-em", "em.pt")
        args = parse(*flags, "--em-updates", 126563, "--dt-updates", 126563)
        self.assertEqual(args.resume_em, Path("em.pt"))
        self.assertIsNone(args.seed)
        for extra in [("--dt-updates", 1), ("--em-updates", 0), ("--em-updates", -1),
                      ("--em-updates", 2, "--encoder-checkpoint", "other.pt"),
                      ("--em-updates", 2, "--resume-dt", "dt.pt"),
                      ("--evaluate-checkpoint", "dt.pt", "--task-bank", "tasks", "--eval-protocol", "eval")]:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(*flags, *extra)


@unittest.skipUnless(find_spec("h5py"), "requires h5py")
class ResumeEMTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = collection(self.root / "train", [(i, 3, 1) for i in range(1, 8)])
        val = collection(self.root / "val", [(10, 3, 2)])
        for path in (train, val):
            tag(path, "a" * 64)
        self.records = ("--train-records", train.parent, "--validation-records", val.parent)
        self.config = self.root / "tiny.yaml"
        self.config.write_text(yaml.safe_dump(dict(
            yaml.safe_load(CONFIG.read_text()), n_embd=16, n_head=2, n_layer=1, episode_limit=4,
            dropout=0.2, batch_episodes=4, checkpoint_interval=1)))

    def train(self, name, *flags):
        args = parse(*self.records, "--device", "cpu", "--results", self.root / name, *flags)
        entry.train_offline(args, torch.device("cpu"), 0, 1)
        return next(args.results.rglob("run.json")).parent

    def test_dropout_optimizer_and_dt_match_uninterrupted_training(self):
        budget = ("--em-updates", 3, "--dt-updates", 1)
        initial = self.train("initial", "--seed", 7, "--config", self.config, *budget)
        source = initial / "em/checkpoints/00000001.pt"
        resumed = self.train("resumed", "--resume-em", source, *budget)
        run = json.loads((resumed / "run.json").read_text())
        self.assertEqual(run["resume_stage"], "em")
        self.assertEqual(run["resume_checkpoint"], str(source))
        self.assertEqual(run["resumed_optimizer_step"], 1)
        self.assertEqual(run["config"]["seed"], 7)
        self.assertEqual(run["config"]["tabx_reward_mode"], "positive_alive_v1")
        updates = [json.loads(line) for line in (resumed / "em/updates.jsonl").read_text().splitlines()]
        self.assertEqual([u["optimizer_step"] for u in updates], [2, 3])
        self.assertEqual(updates[-1]["task_cumulative_draws"], 12)
        self.assertEqual(run["index_encoder_source"], str(resumed / "em/checkpoints/00000003.pt"))
        self.assertEqual(json.loads((resumed / "index.jsonl").read_text())["optimizer_step"], 0)
        self.assertTrue((resumed / "retrieval_preflight.jsonl").is_file())
        self.assertEqual(run["final_checkpoint"], str(resumed / "dt/checkpoints/00000001.pt"))
        for name in ("em/checkpoints/00000003.pt", "dt/checkpoints/00000001.pt"):
            actual = entry.load_checkpoint(resumed / name)
            expected = entry.load_checkpoint(initial / name)
            for key in ("model", "optimizer", "scaler", "torch_rng_by_rank"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            for key in ("state", "sampling", "index_version", "config"):
                self.assertEqual(actual[key], expected[key])

    def test_old_em_checkpoint_replays_skipped_attempts_and_stops_before_dt(self):
        initial = self.train("initial", "--seed", 0, "--config", self.config, "--em-updates", 1)
        saved = entry.load_checkpoint(initial / "em/checkpoints/00000001.pt")
        del saved["sampling"], saved["torch_rng_by_rank"]
        saved["state"].update(attempted_updates=2, abnormal_updates=1)
        source = self.root / "old.pt"
        torch.save(saved, source)
        resumed = self.train("resumed", "--resume-em", source, "--em-updates", 2)
        row = json.loads((resumed / "em/updates.jsonl").read_text())
        self.assertEqual((row["optimizer_step"], row["attempted_updates"], row["abnormal_updates"]), (2, 3, 1))
        self.assertEqual((row["training_episodes"], row["task_cumulative_draws"]), (8, 12))
        state = entry.load_checkpoint(resumed / "em/checkpoints/00000002.pt")
        self.assertTrue(state["optimizer"]["state"])
        for parameter in state["optimizer"]["state"].values():
            self.assertEqual(parameter["step"].item(), 2)
        self.assertFalse((resumed / "dt").exists())
        self.assertFalse((resumed / "index.jsonl").exists())

    def test_reject_wrong_stage_budget_settings_reward_and_splits(self):
        initial = self.train("initial", "--seed", 0, "--config", self.config, "--em-updates", 1)
        saved = entry.load_checkpoint(initial / "em/checkpoints/00000001.pt")
        overrides = self.root / "changed.yaml"
        overrides.write_text("batch_episodes: 8\n")
        cases = [
            ({"stage": "dt"}, (), "EM training checkpoint"),
            ({"scaler": None}, (), "scaler"),
            ({"optimizer": {}}, (), "optimizer"),
            ({"state": saved["state"] | {"attempted_updates": 0}}, (), "attempted_updates"),
            ({"index_version": "stale"}, (), "DEM index"),
            ({}, ("--em-updates", 1), "must exceed"),
            ({}, ("--seed", 1), "seed"),
            ({}, ("--action-labels", "reference"), "action labels"),
            ({}, ("--config", overrides), "batch_episodes"),
            ({"tabx_reward": saved["tabx_reward"] | {"core_sha256": "wrong"}}, (), "core_sha256"),
            ({"train_version": "wrong"}, (), "training and validation"),
            ({"encoder_data_version": "wrong"}, (), "training and validation"),
            ({"validation_version": "wrong"}, (), "training and validation"),
        ]
        for changes, extra, error in cases:
            with self.subTest(error=error), patch.object(entry, "load_checkpoint", return_value=saved | changes):
                with self.assertRaisesRegex(ValueError, error):
                    self.train("bad", "--resume-em", "em.pt", "--em-updates", 2, *extra)
        self.assertFalse((self.root / "bad").exists())
