from contextlib import contextmanager
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

AVAILABLE = find_spec("h5py") and find_spec("jax")
if AVAILABLE:
    import h5py
    from src.tabx_maicc.h5_records import file_digest
    from src.tabx_reward.spec import POSITIVE_ALIVE, reward_identity
    from tabx_reward_tools.publish import publish
    from tabx_reward_tools.reader import discover, load_bank, read_shard
    from tabx_reward_tools.relabel import process
    from tabx_reward_tools.verify import verify


def make_shard(path, metadata, seed):
    # First episode is a timeout win. The second ends in mutual destruction.
    hp = np.array([[100, 100], [100, 60], [90, 60], [100, 100], [0, 0]], np.float32)
    state = np.zeros((5, 340), np.float32)
    slots = [0, 10]
    units = state[:, :280].reshape(5, 20, 14)
    units[:, slots, 0], units[:, slots, 1], units[:, slots, 12] = hp, hp / 100, hp > 0
    obs = np.full((5, 10, 378), seed, np.float32)
    actions = np.full((3, 10, 1), 7, np.int64)
    actions[:, 0, 0] = 1
    avail = np.zeros((5, 10, 8), np.uint8)
    avail[:, :, 7] = 1
    avail[units[:, :10, 12].astype(bool)] = 1
    hashes = [sha256(obs[f].tobytes() + state[f].tobytes() + actions[s].tobytes()).hexdigest()
              for f, s in [(slice(0, 3), slice(0, 2)), (slice(3, 5), slice(2, 3))]]
    with h5py.File(path, "w") as data:
        data.attrs["schema_version"] = "tabx-hdf5-2"
        data.attrs["metadata"] = json.dumps(dict(metadata, unit_slots=slots, label_source="executed_actions"))
        for key, values, dtype in (
            ("frame_offsets", [0, 3, 5], "int64"), ("step_offsets", [0, 2, 3], "int64"),
            ("length", [2, 1], "int64"), ("seed", [seed, seed + 1], "int64"),
            ("end_reason", [2, 3], "uint8"), ("is_win", [1, 0], "uint8"), ("winner", [0, -1], "int8"),
            ("hit_time_limit", [1, 0], "uint8"),
            ("return", [1.3, -1], "float64"), ("trajectory_hash", hashes, "S64"),
            ("ally_hp_ratio", [0.9, 0], "float32"), ("enemy_hp_ratio", [0.6, 0], "float32"),
        ):
            data["episodes/" + key] = np.array(values, dtype=dtype)
        data["frames/state"] = state
        data["frames/obs"] = obs
        data["frames/alive"] = units[:, :10, 12].astype("uint8")
        data["frames/present"] = np.tile(np.eye(1, 10, dtype="uint8"), (5, 1))
        data["frames/avail_actions"] = avail
        data["transitions/actions"] = actions
        data["transitions/terminated"] = np.array([[0], [1], [1]], "uint8")
        data["transitions/reward"] = np.array([[0.4], [0.9], [-1]], "float32")


def write_manifest(path, metadata):
    entry = dict(path=path.name, bytes=path.stat().st_size, sha256=file_digest(path))
    (path.parent / "manifest.json").write_text(json.dumps(dict(metadata=metadata, shards=[entry])))


@unittest.skipUnless(AVAILABLE, "requires h5py and JAX")
class RewardToolsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "data-split"
        self.out = self.base / "new" / "data-split"
        self.bank = self.base / "bank.json"
        scenario = dict(teams=[[0], [1]], is_disabled=[[False], [False]], healths=[[100], [100]])
        task = dict(task_id=42, scenario=scenario, zone_scenario=dict(n_zone=0))
        self.bank.write_text(json.dumps(dict(schema_version="1.0", tasks=[task])))
        self.digest, self.tasks = load_bank(self.bank)
        self.original = {}
        for split, seed in (("train", 11), ("val", 15)):
            for tier in ("half", "high"):
                meta = dict(task_id="42", tier=tier, checkpoint_hash="coach-" + tier,
                            bank_hash=self.digest, layout_version="tabx-entity-slots-v2",
                            tier_metrics={"old": True}, episode_limit=2, timeout_rule="hp")
                directory = self.root / split / "42" / tier
                directory.mkdir(parents=True)
                path = directory / "shard.h5"
                target = self.base / "data-merged" / f"{split}-{tier}.h5"
                target.parent.mkdir(exist_ok=True)
                make_shard(target, meta, seed)
                path.symlink_to(target)
                write_manifest(path, meta)
                self.original[path] = file_digest(path)

    @contextmanager
    def edit_first(self, **updates):
        """Keep both hash layers valid so corruption reaches the semantic checks."""
        path = next(iter(self.original))
        metadata = json.loads((path.parent / "manifest.json").read_text())["metadata"]
        with h5py.File(path.resolve(), "r+") as data:
            if updates:
                metadata.update(updates)
                data.attrs["metadata"] = json.dumps(json.loads(data.attrs["metadata"]) | updates)
            yield data
            frames = data["episodes/frame_offsets"][:]
            steps = data["episodes/step_offsets"][:]
            for i in range(len(steps) - 1):
                f, s = slice(*frames[i:i + 2]), slice(*steps[i:i + 2])
                digest = sha256(data["frames/obs"][f].tobytes() + data["frames/state"][f].tobytes()
                                + data["transitions/actions"][s].tobytes())
                data["episodes/trajectory_hash"][i] = digest.hexdigest()
        write_manifest(path, metadata)

    def read_first(self):
        source, = discover(next(iter(self.original)).parent, self.digest)
        return read_shard(source, self.tasks)

    def test_uses_pre_action_mask(self):
        with self.edit_first() as data:
            data["frames/avail_actions"][1, 0, 1] = 0
            data["transitions/actions"][1, 0, 0] = 2
        self.assertEqual(len(self.read_first()), 2)

    def test_reject_illegal_executed_action(self):
        with self.edit_first() as data:
            data["frames/avail_actions"][0, 0, 1] = 0
        with self.assertRaisesRegex(ValueError, "seed=11.*Illegal executed action: step=0, agent=0, action=1"):
            self.read_first()

    def test_reject_non_idle_inactive_unit(self):
        with self.edit_first() as data:
            data["transitions/actions"][2, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, "seed=12.*Illegal executed action: step=0, agent=1"):
            self.read_first()

    def test_reject_invalid_frame_masks(self):
        cases = (
            ("avail_actions", (0, 1, 3), 1, "Inactive units must allow only IDLE"),
            ("avail_actions", (4, 0, 3), 1, "Inactive units must allow only IDLE"),
            ("avail_actions", (2, 0), 0, "Empty legal action set"),
            ("avail_actions", (0, 0, 2), 2, "Non-binary available actions"),
            ("alive", (0, 1), 1, "Placeholder unit cannot be alive"),
        )
        for field, index, value, message in cases:
            with self.subTest(field=field, index=index):
                with self.edit_first() as data:
                    original = data["frames/" + field][index]
                    data["frames/" + field][index] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.read_first()
                with self.edit_first() as data:
                    data["frames/" + field][index] = original

    def test_reject_out_of_range_action(self):
        for action in (-1, 8):
            with self.subTest(action=action):
                with self.edit_first() as data:
                    data["transitions/actions"][0, 0, 0] = action
                with self.assertRaisesRegex(ValueError, "Executed action out of range"):
                    self.read_first()

    def set_outcome(self, ally, enemy, *, win, winner, reason, mid_enemy=60, **rules):
        """Keep old rewards and final HP consistent with the test's chosen labels."""
        with self.edit_first(**rules) as data:
            hp = np.array([[100, 100], [100, mid_enemy], [ally, enemy]], np.float32)
            state = data["frames/state"][:3]
            units = state[:, :280].reshape(3, 20, 14)
            units[:, [0, 10], 0] = hp
            units[:, [0, 10], 1] = hp / 100
            units[:, [0, 10], 12] = hp > 0
            data["frames/state"][:3] = state
            data["frames/alive"][2, 0] = int(ally > 0)
            data["frames/avail_actions"][2, 0, :7] = int(ally > 0)
            rewards = np.diff((hp[:, 0] - hp[:, 1]) / 100)
            rewards[-1] += 1 if win else -1
            data["transitions/reward"][:2, 0] = rewards
            data["episodes/return"][0] = rewards.sum(dtype=np.float64)
            data["episodes/ally_hp_ratio"][0] = ally / 100
            data["episodes/enemy_hp_ratio"][0] = enemy / 100
            data["episodes/is_win"][0] = win
            data["episodes/winner"][0] = winner
            data["episodes/end_reason"][0] = reason

    def test_reject_early_timeout(self):
        with self.edit_first(episode_limit=3) as data:
            data["episodes/hit_time_limit"][0] = 0
        with self.assertRaisesRegex(ValueError, "seed=11.*both teams alive before reaching"):
            self.read_first()

    def test_reject_invalid_time_limit_flags(self):
        for flag, message in ((0, "hit_time_limit mismatch"), (2, "Invalid hit_time_limit")):
            with self.subTest(flag=flag):
                with self.edit_first() as data:
                    data["episodes/hit_time_limit"][0] = flag
                with self.assertRaisesRegex(ValueError, message):
                    self.read_first()
        with self.edit_first() as data:
            del data["episodes/hit_time_limit"]
        with self.assertRaisesRegex(ValueError, "Invalid episodes/hit_time_limit"):
            self.read_first()

    def test_reject_invalid_collector_rules(self):
        for limit, rule, message in ((True, "hp", "episode_limit"), (513, "hp", "episode_limit"),
                                     (0, "hp", "episode_limit"), (2, "unknown", "timeout_rule")):
            with self.subTest(limit=limit, rule=rule):
                with self.edit_first(episode_limit=limit, timeout_rule=rule):
                    pass
                with self.assertRaisesRegex(ValueError, message):
                    self.read_first()

    def test_reject_inconsistent_winner(self):
        self.set_outcome(0, 60, win=0, winner=-1, reason=1)
        with self.assertRaisesRegex(ValueError, "seed=11.*Episode outcome mismatch"):
            self.read_first()

    def test_reject_inconsistent_end_reason(self):
        self.set_outcome(90, 0, win=1, winner=0, reason=2)
        with self.assertRaisesRegex(ValueError, "Episode outcome mismatch"):
            self.read_first()

    def test_reject_trajectory_after_elimination(self):
        self.set_outcome(90, 0, win=1, winner=0, reason=1, mid_enemy=0)
        with self.assertRaisesRegex(ValueError, "continues after elimination at step=1"):
            self.read_first()

    def test_elimination_at_time_limit(self):
        for ally, enemy, won in ((90, 0, True), (0, 60, False)):
            with self.subTest(won=won):
                self.set_outcome(ally, enemy, win=int(won), winner=int(not won), reason=1)
                episode = self.read_first()[0]
                self.assertFalse(episode.timeout)
                self.assertEqual(episode.win, won)

    def test_timeout_uses_strict_unrounded_hp_or_loss_rule(self):
        for rule, ally, won in (("hp", 60, False), ("hp", 59, False),
                                ("hp", 60.001, True), ("loss", 90, False)):
            with self.subTest(rule=rule, ally=ally):
                self.set_outcome(ally, 60, win=int(won), winner=int(not won), reason=2, timeout_rule=rule)
                episode = self.read_first()[0]
                self.assertTrue(episode.timeout)
                self.assertEqual(episode.win, won)
                self.set_outcome(ally, 60, win=int(not won), winner=int(won), reason=2, timeout_rule=rule)
                with self.assertRaisesRegex(ValueError, "Episode outcome mismatch"):
                    self.read_first()

    def test_mutual_elimination(self):
        episode = self.read_first()[1]
        self.assertEqual((episode.win, episode.winner, episode.timeout), (False, -1, False))
        self.set_outcome(0, 0, win=0, winner=-1, reason=3)
        self.assertFalse(self.read_first()[0].timeout)

    def test_roundtrip_and_reference_run(self):
        if not find_spec("torch"):
            self.skipTest("requires PyTorch for Records readback")
        from src.tabx_maicc.data import Records
        for split, name in (("train", "train"), ("val", "validation")):
            records = Records([self.root / split], 512, "behavior")
            (self.base / f"{name}_split.json").write_text(json.dumps(records.metadata))
        report = publish(self.root, self.out, self.bank, self.base)
        self.assertEqual(report["records_check"], "passed")
        self.assertEqual(report["reward_relabel"], reward_identity(POSITIVE_ALIVE))
        self.assertEqual(report["summary"]["splits"]["train"]["timeout_wins"], 2)
        self.assertEqual(verify(self.root, self.out, self.bank, self.base)["summary"], report["summary"])
        for row in map(json.loads, (self.out / "shard_map.jsonl").read_text().splitlines()):
            src = self.root / row["source_path"]
            dst = self.out / row["new_path"]
            self.assertTrue(src.is_symlink())
            self.assertFalse(dst.is_symlink() or dst.samefile(src))
            self.assertEqual(file_digest(src), self.original[src])
            self.assertEqual(file_digest(dst), row["new_sha256"])
            with h5py.File(dst, "r") as data:
                self.assertEqual(data["episodes/return"][0], 2)
                self.assertAlmostEqual(data["episodes/return"][1], 0.8, places=6)
                self.assertEqual(json.loads(data.attrs["metadata"])["tier_metrics"], {"old": True})
        with self.assertRaisesRegex(ValueError, "Already relabeled"):
            publish(self.out, self.base / "twice", self.bank)
        with self.assertRaisesRegex(ValueError, "already exists"):
            publish(self.root, self.out, self.bank)
        with h5py.File(dst, "r+") as data:
            data["frames/avail_actions"][0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "non-reward"):
            verify(self.root, self.out, self.bank)

    def test_read_only_audit_and_destination_guards(self):
        sources = discover(self.root / "train" / "42", self.digest, task="42")
        summary, _ = process(sources, self.tasks)
        self.assertEqual(summary["splits"]["42"]["episodes"], 4)
        for path in self.original:
            self.assertEqual(file_digest(path), self.original[path])
        for bad in (self.root / "new", self.base / "data-merged/new"):
            with self.assertRaisesRegex(ValueError, "outside"):
                publish(self.root, bad, self.bank)
        with self.assertRaisesRegex(ValueError, "complete"):
            publish(self.root / "train", self.out, self.bank)
        with self.assertRaisesRegex(ValueError, "bank_hash"):
            discover(self.root, "wrong")

    def test_fail_closed_with_diagnostics_and_original_reward(self):
        path = next(iter(self.original))
        with h5py.File(path.resolve(), "r+") as data:
            data["transitions/reward"][0, 0] = 0
        meta = json.loads((path.parent / "manifest.json").read_text())["metadata"]
        write_manifest(path, meta)
        before = file_digest(path)
        with self.assertRaisesRegex(ValueError, "seed=11.*old_step_error"):
            publish(self.root, self.out, self.bank)
        self.assertFalse(self.out.exists())
        self.assertTrue(list(self.out.parent.rglob("FAILED.txt")))
        self.assertEqual(file_digest(path), before)

    def test_rejects_untrusted_actions_and_manifest(self):
        path = next(iter(self.original))
        with h5py.File(path.resolve(), "r+") as data:
            data["transitions/actions"][0, 0, 0] = 2
        source = discover(self.root, self.digest)[0]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_shard(source, self.tasks)
        write_manifest(path, source.shard.metadata)
        with self.assertRaisesRegex(ValueError, "trajectory_hash"):
            read_shard(discover(self.root, self.digest)[0], self.tasks)
