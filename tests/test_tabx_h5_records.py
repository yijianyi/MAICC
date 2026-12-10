"""Regression checks for the TABX HDF5 v2 frame and transition layout."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch as th
import yaml

from src.tabx_maicc.__main__ import train_offline
from src.tabx_maicc.data import Records, fit_observation_scale
from src.tabx_maicc.h5_records import discover_h5_shards, file_digest, verify_h5_shard

try:
    import h5py
except ImportError:
    h5py = None


def collection(root, episodes, *, tier="half", checkpoint="coach-a"):
    root.mkdir(parents=True)
    path = root / "data.h5"
    metadata = dict(task_id="130", tier=tier, checkpoint_hash=checkpoint)
    seeds, lengths, reasons = map(np.asarray, zip(*episodes))
    frames = np.r_[0, np.cumsum(lengths + 1)]
    steps = np.r_[0, np.cumsum(lengths)]
    with h5py.File(path, "w") as data:
        data.attrs["schema_version"] = "tabx-hdf5-2"
        data.attrs["metadata"] = json.dumps(metadata)
        for name, values in (("length", lengths), ("seed", seeds), ("end_reason", reasons.astype("uint8")),
                             ("frame_offsets", frames), ("step_offsets", steps)):
            data[f"episodes/{name}"] = values
        n_frames = int(frames[-1])
        obs = data.create_dataset("frames/obs", (n_frames, 10, 378), "float32",
                                  chunks=(min(n_frames, 8), 10, 378))
        alive = data.create_dataset("frames/alive", (int(frames[-1]), 10), "uint8")
        present = data.create_dataset("frames/present", alive.shape, "uint8")
        actions = data.create_dataset("transitions/actions", (int(steps[-1]), 10, 1), "int64")
        rewards = data.create_dataset("transitions/reward", (int(steps[-1]), 1), "float32")
        terminated = data.create_dataset("transitions/terminated", rewards.shape, "uint8")
        for i, seed in enumerate(seeds):
            frame_slice = slice(frames[i], frames[i + 1] - 1)
            step_slice = slice(steps[i], steps[i + 1])
            obs[frame_slice, 2, 0] = seed
            obs[frame_slice, 5, 0] = 2 * seed
            obs[frames[i + 1] - 1, 2, 0] = 9999
            for slot in (2, 5):
                alive[frame_slice, slot] = 1
                present[frame_slice, slot] = 1
                actions[step_slice, slot, 0] = seed % 8
            alive[frame_slice, 7] = 1  # Present is false, so this slot must be ignored.
            alive[frames[i], 5] = 0
            actions[steps[i], 5, 0] = 99  # An inactive slot must be zeroed before training.
            rewards[step_slice, 0] = seed / 100
            terminated[steps[i + 1] - 1, 0] = 1
    (root / "manifest.json").write_text(json.dumps({
        "metadata": metadata, "shards": [{"path": path.name, "bytes": path.stat().st_size,
                                         "sha256": file_digest(path)}],
    }))
    return path


def refresh_manifest(path):
    manifest = path.parent / "manifest.json"
    spec = json.loads(manifest.read_text())
    spec["shards"][0].update(bytes=path.stat().st_size, sha256=file_digest(path))
    manifest.write_text(json.dumps(spec))


@unittest.skipIf(h5py is None, "requires h5py")
class TABXH5RecordsTest(unittest.TestCase):
    def test_second_episode_offsets_slots_and_normalization(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "half"
            collection(root, [(10, 2, 1), (13, 3, 1)])
            records = Records([root.parent, root, root], 512, "behavior")
            self.assertEqual(len(records.episodes), 2)
            self.assertEqual(records.steps[:4].tolist(), [2, 4, 2, 0])
            second = records.episodes[1]
            self.assertEqual((second.h5.frame_start, second.start, second.stop), (3, 2, 5))
            self.assertEqual(second.columns, (2, 5))
            episode = records.load(1)
            np.testing.assert_array_equal(episode.obs[:, :, 0], [[13, 26]] * 3)
            np.testing.assert_array_equal(episode.alive, [[True, False], [True, True], [True, True]])
            np.testing.assert_array_equal(episode.actions, [[5, 0], [5, 5], [5, 5]])
            np.testing.assert_allclose(episode.rewards, [.13] * 3)
            records.observation_scale = fit_observation_scale(records)
            self.assertEqual(records.observation_scale["scale"][0], 26)
            np.testing.assert_array_equal(records.load(1).obs[:, :, 0], [[.5, 1.0]] * 3)

    def test_same_seed_tiers_and_both_512_step_endings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            collection(root / "half", [(42, 512, 2)])
            collection(root / "high", [(42, 512, 1)], tier="high", checkpoint="coach-b")
            records = Records([root], 512, "behavior")
            self.assertEqual(len(records.episode_keys), 2)
            self.assertEqual([ep.h5.seed for ep in records.episodes], [42, 42])
            self.assertEqual([records.load(i).terminated[-1] for i in range(2)], [False, True])
            capped = Records([root / "high"], 128, "behavior")
            self.assertEqual(capped.episodes[0].h5.source_length, 512)
            self.assertFalse(capped.load(0).terminated[-1])
            with self.assertRaisesRegex(ValueError, "no reference action labels"):
                Records([root], 512, "reference")

    def test_repacked_episode_overlap_and_version(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            train, validation = root / "train", root / "validation"
            collection(train, [(10, 2, 1), (13, 3, 1)])
            collection(validation, [(13, 3, 1)])
            train_records, val_records = [Records([path], 512, "behavior") for path in (train, validation)]
            self.assertFalse(train_records.records.keys() & val_records.records.keys())
            self.assertEqual(train_records.episode_keys & val_records.episode_keys, val_records.episode_keys)
            self.assertNotEqual(train_records.version, val_records.version)
            self.assertNotEqual(train_records.encoder_version, val_records.encoder_version)
            args = SimpleNamespace(config=None, resume_dt=None, seed=0, action_labels=None, train_records=[train],
                                   validation_records=[validation])
            with self.assertRaisesRegex(ValueError, "share original TABX episodes"):
                train_offline(args, th.device("cpu"), rank=0, world=1)

    def test_resume_dt_keeps_optimizer_progress_when_batching_queries(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            train, validation = root / "train", root / "validation"
            collection(train, [(seed, 3, 1) for seed in range(1, 8)])
            collection(validation, [(10, 3, 1)])
            config = root / "initial.yaml"
            config.write_text(yaml.safe_dump(dict(n_embd=16, n_head=2, n_layer=1, episode_limit=4,
                                                  dropout=0.0, batch_episodes=4, checkpoint_interval=1,
                                                  dt_microbatch_queries=1)))
            args = SimpleNamespace(config=config, resume_dt=None, seed=0, action_labels=None, tensorboard=False,
                                   train_records=[train], validation_records=[validation], index_root=None,
                                   results=root / "initial", encoder_checkpoint=None, em_updates=1, dt_updates=2)
            device = th.device("cpu")
            train_offline(args, device, rank=0, world=1)
            run_dir = next(args.results.rglob("run.json")).parent

            overrides = root / "parallel.yaml"
            overrides.write_text("microbatch_episodes: 4\ndt_microbatch_queries: null\n")
            args.config = overrides
            args.resume_dt = run_dir / "dt/checkpoints/00000001.pt"
            args.results, args.em_updates, args.seed = root / "resumed", 0, None
            train_offline(args, device, rank=0, world=1)
            resumed_dir = next(args.results.rglob("run.json")).parent
            update, = map(json.loads, (resumed_dir / "dt/updates.jsonl").read_text().splitlines())
            original_update = json.loads((run_dir / "dt/updates.jsonl").read_text().splitlines()[-1])
            self.assertEqual(update["optimizer_step"], 2)
            self.assertEqual(update["dt_slot_steps"], original_update["dt_slot_steps"])
            self.assertEqual(update["task_cumulative_draws"], 8)

            resumed = th.load(resumed_dir / "dt/checkpoints/00000002.pt", weights_only=True)
            uninterrupted = th.load(run_dir / "dt/checkpoints/00000002.pt", weights_only=True)
            self.assertEqual(resumed["state"], uninterrupted["state"])
            self.assertEqual(resumed["index_root"], uninterrupted["index_root"])
            self.assertEqual(resumed["index_version"], uninterrupted["index_version"])
            self.assertEqual(resumed["config"]["microbatch_episodes"], 4)
            self.assertTrue(resumed["optimizer"]["state"])
            for parameter in resumed["optimizer"]["state"].values():
                self.assertEqual(parameter["step"].item(), 2)

    def test_rejects_same_size_change_with_or_without_verified_state(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "records"
            path = collection(root, [(10, 2, 1)])
            shard, = discover_h5_shards(root)
            verified = {path.resolve(): verify_h5_shard(shard)}
            with patch("src.tabx_maicc.h5_records.file_digest", wraps=file_digest) as digest:
                Records([root], 512, "behavior", verified_h5=verified)
                digest.assert_not_called()

            with h5py.File(path, "r+") as data:
                data["transitions/reward"][0, 0] = 1.5
            actual = file_digest(path)
            self.assertEqual(path.stat().st_size, shard.size)
            self.assertNotEqual(actual, shard.sha256)
            for cache in (None, verified):
                with self.subTest(verified_h5=cache is not None):
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch") as error:
                        Records([root], 512, "behavior", verified_h5=cache)
                    for detail in (str(path), f"manifest={shard.sha256}", f"actual={actual}"):
                        self.assertIn(detail, str(error.exception))

    def test_rejects_inconsistent_offsets_and_dataset_endpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            offset_collection = root / "offset"
            path = collection(offset_collection, [(10, 2, 1), (13, 3, 1)])
            with h5py.File(path, "r+") as data:
                data["episodes/frame_offsets"][1] += 1
            refresh_manifest(path)
            with self.assertRaisesRegex(ValueError, "frame/step offsets"):
                Records([offset_collection], 512, "behavior")

            endpoint_collection = root / "endpoint"
            path = collection(endpoint_collection, [(10, 2, 1)])
            with h5py.File(path, "r+") as data:
                del data["transitions/reward"]
                data.create_dataset("transitions/reward", (3, 1), "float32")
            refresh_manifest(path)
            with self.assertRaisesRegex(ValueError, "transitions/reward"):
                Records([endpoint_collection], 512, "behavior")


if __name__ == "__main__":
    unittest.main()
