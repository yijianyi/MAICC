"""Reward data contracts, training and pinned TABX rollout regression checks."""

import csv
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

import eval_1206
from src.tabx_maicc import __main__ as entry
from src.tabx_maicc.data import Records, trajectory_features
from src.tabx_maicc.evaluate import MAICC_ROOT, TABXRollout
from src.tabx_maicc.h5_records import discover_h5_shards, file_digest, verify_h5_shard
from src.tabx_maicc.memory import Memory
from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, reward_identity

if find_spec("h5py"):
    import h5py
    from test_tabx_h5_records import collection, refresh_manifest


REPO = MAICC_ROOT / "TABX"
REVISION = "f218a29009d53059cccb0c44ce358ef2ccc3d249"
BANK = os.environ.get("TABX_TEST_TASK_BANK")
CONFIG = MAICC_ROOT / "src/config/algs/MAICC_TABX_8GPU_ALIVE_V1.yaml"


def tag(path, bank_hash, *, manifest_only=False, identity=None):
    manifest = path.parent / "manifest.json"
    value = json.loads(manifest.read_text())
    meta = value["metadata"]
    meta.update(layout_version="tabx-entity-slots-v2", bank_hash=bank_hash,
                reward_relabel=identity if identity is not None else reward_identity(POSITIVE_ALIVE))
    manifest.write_text(json.dumps(value))
    if not manifest_only:
        with h5py.File(path, "r+") as data:
            data.attrs["metadata"] = json.dumps(meta)
            offsets = data["episodes/step_offsets"][:]
            wins = np.zeros(len(offsets) - 1, dtype=np.uint8)
            returns = np.zeros(len(wins), dtype=np.float64)
            for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
                won = i % 2 == 0
                values = np.zeros(b - a, dtype=np.float32)
                if len(values) == 1:
                    values[0] = 2.0 if won else 0.75
                else:
                    values[0] = 0.25
                    values[-1] = 1.75 if won else 0.5
                data["transitions/reward"][a:b, 0] = values
                wins[i] = won
                returns[i] = values.sum(dtype=np.float64)
            for name, values in (("is_win", wins), ("return", returns)):
                key = f"episodes/{name}"
                if key in data:
                    data[key][:] = values
                else:
                    data.create_dataset(key, data=values)
        refresh_manifest(path)


class ScriptedRollout:
    """Exercise the actual DT, DEM and logging loop with short deterministic outcomes."""
    allies = tuple(range(10))
    idle = 0
    enemy_policy = "medium"
    stepped = False
    provenance = {"environment_module": "fixture", "revision": REVISION}

    def __init__(self, *args, reward_mode):
        self.reward_mode = reward_mode

    def reset(self, task, seed):
        self.won = seed == 101
        self.t = 0

    def observe(self):
        return np.zeros((10, 378), np.float32), np.ones((10, 8), bool), np.arange(10) == 2

    def actions(self, controlled):
        return controlled

    def step(self, actions):
        self.t += 1
        if self.t == 1:
            return 0.25, False, False, False
        self.last_combat_stats = dict(
            ally_alive_ratio=0.5 if self.won else 0, ally_hp_ratio=0.375 if self.won else 0,
            ally_deaths=1 if self.won else 2, enemy_deaths=2, damage_sum=0.5,
            kill_sum=0.125, alive_sum=0.125, dense_sum=0.75, win_bonus=1.25 if self.won else 0)
        return (1.75 if self.won else 0.5), True, self.won, self.won


@unittest.skipUnless(find_spec("h5py"), "requires h5py")
class RewardIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bank = self.root / "tasks.json"
        self.bank.write_text("{}")
        self.bank_hash = file_digest(self.bank)
        self.train = collection(self.root / "train", [(i, 2, 1) for i in range(1, 8)])
        self.val = collection(self.root / "val", [(10, 2, 2)])
        self.config = yaml.safe_load(CONFIG.read_text())
        self.args = SimpleNamespace(train_records=[self.train.parent], validation_records=[self.val.parent])

    def test_legacy_versions_and_no_eager_jax(self):
        subprocess.run([sys.executable, "-c", "import sys, src.tabx_maicc.__main__; "
                        "assert 'jax' not in sys.modules and 'src.tabx_reward.core' not in sys.modules"],
                       env={k: v for k, v in os.environ.items() if k != "USE_FLAX"}, check=True)
        original = Records(self.args.train_records, 512, "behavior")
        self.assertEqual(original.reward_identity, reward_identity(LEGACY))
        self.assertNotIn("reward_relabel", json.dumps(original.metadata))
        self.assertEqual(entry.checkpoint_reward({"config": {}}), original.reward_identity)
        tag(self.train, self.bank_hash)
        new = Records(self.args.train_records, 512, "behavior")
        self.assertNotEqual(new.version, original.version)
        self.assertNotEqual(new.encoder_version, original.encoder_version)
        self.assertEqual(new.metadata["episodes"], original.metadata["episodes"])
        with self.assertRaisesRegex(ValueError, "mode"):
            entry.check_reward_data({}, "behavior", new)
        with self.assertRaisesRegex(ValueError, "min_return"):
            entry.check_reward_data(self.config | {"min_return": -2}, "behavior", new)
        with self.assertRaisesRegex(ValueError, "behavior"):
            entry.check_reward_data(self.config, "reference", new)

    def test_mixed_markers_splits_and_npy_fail(self):
        tag(self.train, self.bank_hash, manifest_only=True)
        with self.assertRaisesRegex(ValueError, "data.h5.*reward_relabel"):
            Records(self.args.train_records, 512, "behavior")
        tag(self.train, self.bank_hash)
        for key in ("spec_sha256", "core_sha256", "mode"):
            identity = reward_identity(POSITIVE_ALIVE) | {key: "corrupt"}
            tag(self.train, self.bank_hash, manifest_only=True, identity=identity)
            with self.assertRaisesRegex(ValueError, f"data.h5.*{key}"):
                Records(self.args.train_records, 512, "behavior")
        tag(self.train, self.bank_hash)
        with self.assertRaisesRegex(ValueError, "train vs validation"):
            entry.training_records(self.args, 512, "behavior", 0, 1)
        with self.assertRaisesRegex(ValueError, "Mixed TABX rewards"):
            Records([self.root], 512, "behavior")
        np.save(self.root / "obs_flat.npy", np.zeros(1))
        with self.assertRaisesRegex(ValueError, "NPY"):
            Records([self.root], 512, "behavior")

    def test_only_legacy_can_be_truncated(self):
        legacy = Records(self.args.train_records, 1, "behavior")
        self.assertEqual(legacy.counts["capped"], 7)
        self.assertEqual(legacy.episodes[0].length, 1)
        tag(self.train, self.bank_hash)
        with self.assertRaisesRegex(ValueError, r"data.h5.*truncated.*seed=1, source_length=2, "
                                                r"episode_limit=1, capped_episodes=7"):
            Records(self.args.train_records, 1, "behavior")
        for limit in (2, 128):
            records = Records(self.args.train_records, limit, "behavior")
            self.assertEqual(records.counts["capped"], 0)
            self.assertEqual(records.load(0).rewards.sum(), 2)

    def test_validation_rejects_truncation(self):
        longer = collection(self.root / "longer", [(10, 3, 2)])
        self.args.validation_records = [longer.parent]
        tag(self.train, self.bank_hash)
        tag(longer, self.bank_hash)
        with self.assertRaisesRegex(ValueError, "longer.*truncated.*seed=10"):
            entry.training_records(self.args, 2, "behavior", 0, 1, config=self.config)

    def test_entry_rejects_previously_capped_records(self):
        tag(self.train, self.bank_hash)
        tag(self.val, self.bank_hash)
        train, val = entry.training_records(self.args, 2, "behavior", 0, 1, config=self.config)
        for name, records in (("train", train), ("validation", val)):
            with self.subTest(split=name), patch.dict(records.counts, capped=1):
                with self.assertRaisesRegex(ValueError, f"{name} contains 1 truncated"):
                    entry.check_reward_data(self.config, "behavior", train, val)

    def test_eval_rejects_truncated_training_records_before_model_load(self):
        tag(self.train, self.bank_hash)
        self.args.evaluate_checkpoint = self.root / "dt.pt"
        state = dict(semantics_version=2, stage="dt", index_version="fixture", action_labels="behavior",
                     config=dict(self.config, episode_limit=1), reward={"mode": "shared_team_0"},
                     tabx_reward=reward_identity(POSITIVE_ALIVE))
        with patch.object(entry, "load_checkpoint", return_value=state), patch.object(entry, "TABXAgent") as model:
            with self.assertRaisesRegex(ValueError, "truncated"):
                entry.evaluate_checkpoint(self.args, torch.device("cpu"))
            model.assert_not_called()

    def test_reject_legacy_reward_with_positive_metadata(self):
        tag(self.train, self.bank_hash)
        with h5py.File(self.train, "r+") as data:
            data["transitions/reward"][0, 0] = -0.25
            data["episodes/return"][0] = data["transitions/reward"][:2, 0].sum(dtype=np.float64)
        refresh_manifest(self.train)
        shard, = discover_h5_shards(self.train.parent)
        verified = {shard.path: verify_h5_shard(shard)}
        for cache in (None, verified):
            with self.assertRaisesRegex(ValueError, "episode=0 seed=1.*negative reward step=0"):
                Records(self.args.train_records, 512, "behavior", verified_h5=cache)

    def test_reject_invalid_reward_sequences(self):
        cases = (
            (0, [np.nan, 1.75], "non-finite reward"),
            (1, [0.25, np.inf], "non-finite reward"),
            (0, [0.25, 1.5], "winning return must be 2.0"),
            (1, [0.25, 1.0], "losing return outside"),
            (0, [2.0, 0.0], "premature Completion"),
            (0, [1.25, 0.75], "nonterminal dense reward exceeds"),
            (1, [0.1, 0.5], "invalid reward quantization"),
        )
        for i, values, message in cases:
            with self.subTest(episode=i, values=values):
                tag(self.train, self.bank_hash)
                with h5py.File(self.train, "r+") as data:
                    a, b = data["episodes/step_offsets"][i:i + 2]
                    data["transitions/reward"][a:b, 0] = values
                    data["episodes/return"][i] = data["transitions/reward"][a:b, 0].sum(dtype=np.float64)
                refresh_manifest(self.train)
                with self.assertRaisesRegex(ValueError, f"episode={i} seed={i + 1}.*{message}"):
                    Records(self.args.train_records, 512, "behavior")

    def test_reject_invalid_labels_and_returns(self):
        cases = (
            ("episodes/return", 1, 0.75 + 2**-20, "episode return mismatch"),
            ("episodes/return", 0, np.nan, "non-finite episode return"),
            ("episodes/is_win", 0, 2, "invalid episodes/is_win"),
            ("transitions/terminated", (0, 0), 2, "invalid terminated flags"),
            ("transitions/terminated", (0, 0), 1, "invalid terminal transition"),
            ("transitions/terminated", (1, 0), 0, "invalid terminal transition"),
        )
        tag(self.train, self.bank_hash)
        for field, index, value, message in cases:
            with self.subTest(field=field, index=index, value=value):
                with h5py.File(self.train, "r+") as data:
                    original = data[field][index]
                    data[field][index] = value
                refresh_manifest(self.train)
                with self.assertRaisesRegex(ValueError, message):
                    Records(self.args.train_records, 512, "behavior")
                with h5py.File(self.train, "r+") as data:
                    data[field][index] = original

    def test_require_win_and_return_datasets(self):
        for name in ("is_win", "return"):
            field = f"episodes/{name}"
            for variant in ("missing", "wrong_dtype", "wrong_shape"):
                with self.subTest(field=field, variant=variant):
                    path = collection(self.root / f"{name}-{variant}", [(1, 2, 1)])
                    tag(path, self.bank_hash)
                    with h5py.File(path, "r+") as data:
                        dtype = data[field].dtype
                        del data[field]
                        if variant == "wrong_dtype":
                            data.create_dataset(field, (1,), dtype="int64")
                        if variant == "wrong_shape":
                            data.create_dataset(field, (1, 1), dtype=dtype)
                    refresh_manifest(path)
                    with self.assertRaisesRegex(ValueError, f"Invalid HDF5 dataset {field}"):
                        Records([path.parent], 512, "behavior")

    def test_single_step_win_and_zero_loss(self):
        single = collection(self.root / "single", [(31, 1, 1), (32, 1, 1)])
        tag(single, self.bank_hash)
        with h5py.File(single, "r+") as data:
            data["transitions/reward"][1, 0] = 0
            data["episodes/return"][1] = 0
        refresh_manifest(single)
        records = Records([single.parent], 1, "behavior")
        self.assertEqual(records.load(0).rewards.tolist(), [2.0])
        self.assertEqual(records.load(1).rewards.tolist(), [0.0])

    def test_timeout_win_completes_without_natural_termination(self):
        tag(self.val, self.bank_hash)
        episode = Records(self.args.validation_records, 2, "behavior").load(0)
        rtg, post = trajectory_features(torch.from_numpy(episode.rewards), torch.from_numpy(episode.terminated), 2)
        self.assertEqual(rtg[0].item(), 2)
        self.assertFalse(episode.terminated[-1])
        self.assertEqual(post[:, 2].tolist(), [0, 1])

    def test_ddp_reports_peer_failure(self):
        def gather(outputs, error):
            self.assertIsNone(error)
            outputs[:] = [None, "inconsistent reward_relabel"]

        with patch.object(entry.dist, "broadcast_object_list"), patch.object(
                entry.dist, "all_gather_object", side_effect=gather):
            with self.assertRaisesRegex(ValueError, "rank 1.*reward_relabel"):
                entry.training_records(self.args, 512, "behavior", 0, 2)

    def test_training_resume_evaluation_and_csv(self):
        tag(self.train, self.bank_hash)
        tag(self.val, self.bank_hash)
        records = Records(self.args.train_records, 512, "behavior")
        for i, expected in enumerate((2.0, 0.75)):
            episode = records.load(i)
            rtg, post = trajectory_features(torch.from_numpy(episode.rewards),
                                            torch.from_numpy(episode.terminated), 2)
            self.assertEqual(rtg[0].item(), expected)
            self.assertTrue((rtg[1:] <= rtg[:-1]).all())
            self.assertEqual(post[:, 2].tolist(), [0, float(i == 0)])
        self.assertFalse(Records(self.args.validation_records, 512, "behavior").load(0).terminated[-1])
        config = self.root / "tiny.yaml"
        config.write_text(yaml.safe_dump(dict(self.config, n_embd=16, n_head=2, n_layer=1, episode_limit=4,
                                               dropout=0.0, batch_episodes=4, checkpoint_interval=1)))
        args = self.args
        args.__dict__.update(config=config, resume_dt=None, seed=0, action_labels="behavior", tensorboard=False,
                             index_root=None, results=self.root / "initial", encoder_checkpoint=None,
                             em_updates=1, dt_updates=1)
        device = torch.device("cpu")
        entry.train_offline(args, device, 0, 1)
        run = next(args.results.rglob("run.json"))
        meta = json.loads(run.read_text())
        identity = reward_identity(POSITIVE_ALIVE)
        self.assertEqual(meta["tabx_reward"], identity)
        self.assertEqual(meta["reward"]["offline"], "transitions/reward[:,0]")
        self.assertEqual(meta["reward_audit"]["tabx_revision"], REVISION)
        dt = Path(meta["final_checkpoint"])
        em = run.parent / "em/checkpoints/00000001.pt"
        for path in (em, dt):
            state = entry.load_checkpoint(path)
            self.assertEqual(entry.checkpoint_reward(state), identity)
            damaged = state | {"tabx_reward": identity | {"core_sha256": "old"}}
            with self.assertRaisesRegex(ValueError, "core_sha256"):
                entry.check_model(damaged, records.schema, state["config"])
            del state["tabx_reward"]
            with self.assertRaisesRegex(ValueError, "missing reward"):
                entry.checkpoint_reward(state)
        args.resume_dt, args.em_updates, args.dt_updates = dt, 0, 2
        args.config, args.results = None, self.root / "resumed"
        entry.train_offline(args, device, 0, 1)
        resumed = json.loads(next(args.results.rglob("run.json")).read_text())
        self.assertEqual(resumed["tabx_reward"], identity)
        self.assertEqual(resumed["index_version"], meta["index_version"])
        self.assertEqual(resumed["resumed_optimizer_step"], 1)

        plan = dict(tabx_revision=REVISION, physics="default",
                    tasks=[dict(task="130", seeds=[101, 102]), dict(task="657", seeds=[102])])
        args.results = self.root / "eval"
        args.eval_protocol = self.root / "protocol.json"
        args.eval_protocol.write_text(json.dumps(plan))
        args.task_bank, args.tabx_repo, args.evaluate_checkpoint = self.bank, REPO, dt
        insert = Memory.insert
        with patch.object(entry, "TABXRollout", ScriptedRollout), patch.object(
                Memory, "insert", autospec=True, side_effect=insert) as remember, patch.object(
                entry, "checkpoint_reward", side_effect=AssertionError), patch.object(
                entry, "file_digest", side_effect=AssertionError), patch(
                "src.tabx_maicc.memory.encoder_version", side_effect=AssertionError), patch(
                "src.tabx_maicc.h5_records.file_digest", side_effect=AssertionError), patch(
                "src.tabx_maicc.data.digest", side_effect=AssertionError), patch(
                "src.tabx_reward.spec.reward_identity", side_effect=AssertionError):
            entry.evaluate_checkpoint(args, device)
            progress = json.loads((args.results / "progress.json").read_text())
            self.assertEqual(progress["status"], "complete")
            args.resume_eval = args.results
            with patch.object(ScriptedRollout, "reset", side_effect=AssertionError):
                entry.evaluate_checkpoint(args, device)
            args.action_mode = "greedy"
            with self.assertRaisesRegex(ValueError, "eval_options"):
                entry.evaluate_checkpoint(args, device)
        remember.assert_called_once()
        np.testing.assert_array_equal(remember.call_args.args[-1].rewards, [0.25, 1.75])
        summary_path = next(args.results.rglob("eval_summary.json"))
        summary = json.loads(summary_path.read_text())
        self.assertEqual((summary["wins"], summary["episodes"]), (1, 3))
        self.assertEqual(summary["tabx_reward"], {"mode": POSITIVE_ALIVE})
        self.assertEqual(summary["reward_spec"], entry.resolve_spec(POSITIVE_ALIVE))
        self.assertNotIn("sha256", json.dumps(summary))
        rows = [json.loads(line) for line in (summary_path.parent / "episodes.jsonl").read_text().splitlines()]
        self.assertEqual([e["return"] for e in rows], [2, 0.75, 0.75])
        eval_1206.report(args.results, plan)
        self.assertTrue((args.results / "metrics.csv").exists())
        with (args.results / "combat_metrics.csv").open(encoding="utf-8-sig") as stream:
            all_tasks, task, zero = list(csv.DictReader(stream))
        self.assertEqual(all_tasks["win_ally_alive_ratio"], "0.5")
        self.assertEqual(task["mean_ally_deaths"], "1.5")
        self.assertEqual(zero["win_samples"], "0")
        self.assertEqual(zero["win_ally_hp_ratio"], "")
        rows[1]["return"] = 2
        with self.assertRaises(ValueError):
            eval_1206.check_combat(rows)

    def test_legacy_report_without_combat_fields(self):
        plan = dict(tasks=[dict(task="130", seeds=[101])])
        row = dict(task="130", seed=101, win=False, timeout=False, episode_length=2)
        row["return"] = -0.25
        (self.root / "eval_summary.json").write_text(json.dumps(dict(episodes=1, wins=0)))
        (self.root / "episodes.jsonl").write_text(json.dumps(row))
        eval_1206.report(self.root, plan)
        self.assertTrue((self.root / "metrics.csv").is_file())
        self.assertFalse((self.root / "combat_metrics.csv").exists())


@unittest.skipUnless(find_spec("jax"), "requires JAX")
class WrapperTests(unittest.TestCase):
    def test_native_fields_and_timeout_top_up(self):
        from src.tabx_maicc.reward_wrapper import TABXPositiveAliveWrapper

        def native(hp):
            state = {}
            for i, value in enumerate(hp):
                status = SimpleNamespace(health=np.array([value]), is_alive=np.array([value > 0]),
                                         is_disabled=np.array([i == 1]))
                state[i] = SimpleNamespace(status=status, team=np.array([int(i == 2)]))
            return {"state": state, "physics_params": object()}

        before = native([100, 200, 100])
        after = native([0, 200, 90])
        obs, actions, key = object(), object(), object()
        done = {"__all__": np.array(True)}
        info = {"truncation": np.array([True]), "is_win": np.array([0, 1]), "done_reward": np.array([-1, 1])}
        base = SimpleNamespace(unit_keys=[0, 1, 2])
        from unittest.mock import Mock
        base.reset = Mock(return_value=(obs, before))
        base.get_avail_actions = Mock(return_value=actions)
        base.step = Mock(return_value=(obs, after, np.array([-1.9, 1.9]), done, info))
        env = TABXPositiveAliveWrapper(base)
        initial, state = env.reset(key, None)
        base.reset.assert_called_once_with(key, None)
        self.assertIs(initial, obs)
        self.assertIs(env.get_avail_actions(state), actions)
        base.get_avail_actions.assert_called_once_with(before)
        actual, nxt, rewards, ended, stats = env.step(key, state, actions)
        base.step.assert_called_once_with(key, before, actions)
        self.assertIs(actual, obs)
        self.assertIs(ended, done)
        self.assertIs(nxt["state"], after["state"])
        self.assertIs(stats["is_win"], info["is_win"])
        self.assertIs(stats["truncation"], info["truncation"])
        self.assertEqual(rewards[1], 2)
        self.assertGreater(rewards[0], 0)
        self.assertEqual(stats["alive_reward"][0], 0)
        self.assertEqual(stats["deaths"].tolist(), [1, 0])
        self.assertGreater(stats["done_reward"][1], 1)
        with self.assertRaises(ValueError):
            TABXPositiveAliveWrapper(env)


@unittest.skipUnless(BANK and find_spec("jax") and find_spec("flax") and (REPO / ".git").exists(),
                     "set TABX_TEST_TASK_BANK to the 1206 bank for pinned Medium-vs-Medium rollouts")
class PinnedRewardTests(unittest.TestCase):
    def test_same_actions_observations_outcomes_and_replay(self):
        import jax
        from src.tabx_maicc.data import preprocess_obs
        from src.tabx_maicc.reward_wrapper import extract_status
        from src.tabx_reward.core import replay

        tasks = ("130", "657")
        protocol = dict(tabx_revision=REVISION, physics="default",
                        tasks=[dict(task=t, seeds=[101]) for t in tasks])
        env = TABXRollout(REPO, BANK, protocol, (10, 378, 8), 512, reward_mode=POSITIVE_ALIVE)
        base = env.env.env
        reset, step, avail = map(jax.jit, (base.reset, base.step, base.get_avail_actions))
        wrapped_step = env.step_fn

        def capture(*args):
            result = wrapped_step(*args)
            issued.append(np.asarray(result[2]))
            return result

        env.step_fn = capture
        for task in tasks:
            env.reset(task, 101)
            self.assertIsNone(env.last_combat_stats)
            obs, state = reset(jax.random.split(jax.random.key(101))[1], env.params[task])
            hp0, alive0, present, teams = extract_status(state, base.unit_keys)
            hp, alive, issued, winners = [hp0], [alive0], [], []
            for _ in range(512):
                for unit in obs:
                    np.testing.assert_array_equal(obs[unit], env.obs[unit])
                processed, _, _ = env.observe()
                expected = preprocess_obs(np.stack([obs[u] for u in env.allies]), None)
                np.testing.assert_array_equal(processed, expected)
                self.assertTrue(np.isfinite(processed).all())
                expected, actual = avail(state), env.avail_fn(env.state)
                for unit in base.unit_keys:
                    np.testing.assert_array_equal(expected[unit], actual[unit])
                # Use the same per-slot keys as TABXRollout.actions for the controlled side.
                keys = jax.random.split(jax.random.split(env.key)[1], len(base.unit_keys))
                controlled = {}
                for unit, key in zip(env.allies, keys):
                    action = env.idle
                    if env.is_active(unit):
                        action, env.targets[unit] = env.heuristic(
                            key, env.obs[unit], env.targets[unit], base.num_agents, base.max_n_zone,
                            env.enemy_params, env.state["physics_params"])
                    controlled[unit] = action.reshape(()) if hasattr(action, "reshape") else action
                actions = env.actions(controlled)
                obs, state, _, done, info = step(jax.random.split(env.key)[1], state, actions)
                reward, end, timeout, win = env.step(actions)
                self.assertEqual((end, timeout, win), (bool(done["__all__"]), bool(info["truncation"][0]),
                                                       bool(info["is_win"][0])))
                self.assertEqual(reward, issued[-1][0])
                health, live, _, _ = extract_status(state, base.unit_keys)
                hp.append(health)
                alive.append(live)
                winners.append(np.asarray(info["is_win"], bool))
                if end:
                    break
            self.assertTrue(end)
            for unit in obs:
                np.testing.assert_array_equal(obs[unit], env.obs[unit])
            flags = np.arange(len(issued)) == len(issued) - 1
            _, rewards, stats = jax.jit(replay)(np.stack(hp), np.stack(alive), present, teams, flags,
                                                np.stack(winners), np.ones_like(flags))
            np.testing.assert_array_equal(rewards, np.stack(issued))
            self.assertEqual(env.last_combat_stats["win_bonus"], stats["done_reward"][-1, 0])
            self.assertEqual(env.last_combat_stats["dense_sum"], stats["cumulative_dense_reward"][-1, 0])
            total = np.stack(issued).sum(0)[0]
            self.assertTrue(total == 2 if win else 0 <= total <= 1)
            print(f"task={task} steps={len(issued)} win={win} total={total} stats={env.last_combat_stats}")
