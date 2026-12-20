import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from src.tabx_reward.spec import POSITIVE_ALIVE, resolve_spec, reward_identity, validate_reward_identity

try:
    import jax
except ImportError:
    jax = None
else:
    from src.tabx_reward.core import SCALE, init_reward, replay, reward_step


class RewardIdentityTests(unittest.TestCase):
    def test_canonical_and_lazy(self):
        subprocess.run([sys.executable, "-c", "import sys, src.tabx_reward.spec; "
                        "assert 'jax' not in sys.modules and 'src.tabx' not in sys.modules"], check=True)
        spec = resolve_spec(POSITIVE_ALIVE)
        encoded = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        identity = reward_identity(POSITIVE_ALIVE)
        self.assertEqual(identity["spec_sha256"], hashlib.sha256(encoded).hexdigest())
        core = Path(__file__).resolve().parents[1] / "src/tabx_reward/core.py"
        self.assertEqual(identity["core_sha256"], hashlib.sha256(core.read_text().encode()).hexdigest())
        self.assertEqual(validate_reward_identity(identity), identity)
        spec["alive_frame"] = "pre_action"
        self.assertEqual(resolve_spec(POSITIVE_ALIVE)["alive_frame"], "post_action")
        for key in identity:
            with self.assertRaisesRegex(ValueError, key):
                validate_reward_identity({**identity, key: "wrong"}, POSITIVE_ALIVE)
            with self.assertRaisesRegex(ValueError, key):
                validate_reward_identity({k: v for k, v in identity.items() if k != key})
        with self.assertRaises(ValueError):
            resolve_spec("unknown")


def reference(hp, live, teams, present, winners):
    """Independent float64 calculation for a complete episode."""
    hp = hp.astype(np.float64)
    valid = present & live[0] & (hp[0] > 0)
    values = np.where(live, np.clip(hp, 0, hp[0]), 0)
    low = np.minimum.accumulate(values, axis=0)
    rewards = []
    for team in (0, 1):
        own = valid & (teams == team)
        enemy = valid & (teams != team)
        damage = -np.diff(low[:, enemy].sum(1)) / hp[0, enemy].sum()
        kills = np.diff((low[:, enemy] == 0).sum(1)) / enemy.sum()
        survival = ((values[1:, own] > 0).mean(1) + values[1:, own].sum(1) / hp[0, own].sum()) / 2
        dense = (0.8 + 0.2 * survival) * (0.75 * damage + 0.25 * kills)
        cumulative = np.rint(np.minimum(dense.cumsum(), 1) * SCALE) / SCALE
        if winners[team]:
            cumulative[-1] = 2
        rewards.append(np.diff(cumulative, prepend=0))
    return np.stack(rewards, axis=-1)


@unittest.skipUnless(jax, "requires JAX")
class RewardCoreTests(unittest.TestCase):
    def run_episode(self, hp, winners=(False, False), present=None):
        hp = np.asarray(hp, np.float32)
        teams = np.repeat([0, 1], hp.shape[1] // 2)
        if present is None:
            present = np.ones(len(teams), bool)
        done = np.arange(1, len(hp)) == len(hp) - 1
        win = np.array(winners)
        alive = hp > 0
        final, rewards, stats = jax.jit(replay)(hp, alive, present, teams, done, win, np.ones_like(done))
        expected = reference(hp, alive, teams, present, win)
        self.assertEqual(rewards.dtype, np.float32)
        self.assertTrue((rewards >= 0).all())
        np.testing.assert_allclose(rewards, expected, atol=1 / SCALE, rtol=0)
        np.testing.assert_array_equal(rewards, stats["dense_reward"] + stats["done_reward"])
        return final, np.asarray(rewards), stats

    def test_wait_timeout_and_tiny_increments(self):
        _, rewards, stats = self.run_episode(np.full((513, 2), 100), (True, False))
        self.assertFalse(stats["dense_reward"].any())
        np.testing.assert_array_equal(rewards.sum(0), [2, 0])
        hp = np.column_stack((np.ones(513), np.linspace(1, 0.9999, 513)))
        _, rewards, _ = self.run_episode(hp)
        self.assertGreater(rewards[:, 0].sum(), 70 / SCALE)

    def test_minimum_hp_and_death_history(self):
        final, rewards, _ = self.run_episode([[100, x] for x in (100, 60, 100, 60, 30, 0, 100, 0)])
        np.testing.assert_array_equal(rewards[[1, 2, 5, 6]], 0)
        np.testing.assert_array_equal(final.ever_dead, [False, True])
        self.assertEqual(rewards[:, 0].sum(), 1)

    def test_post_action_survival_and_simultaneous_death(self):
        _, rewards, stats = self.run_episode([[100] * 10, [100] * 3 + [0, 0] + [100] * 4 + [0], [0] * 10])
        self.assertAlmostEqual(float(rewards[0, 0]), 0.184, delta=1 / SCALE)
        np.testing.assert_array_equal(stats["deaths"][0], [2, 1])
        np.testing.assert_array_equal(stats["alive_reward"][1], 0)
        self.assertTrue((rewards[1] > 0).all())
        self.assertTrue((rewards.sum(0) <= 1).all())

    def test_dynamic_bonus_includes_final_progress(self):
        _, rewards, stats = self.run_episode([[100] * 10, [100] * 7 + [0] * 3, [100] * 6 + [0] * 4],
                                             (True, False))
        self.assertAlmostEqual(float(stats["done_reward"][-1, 0]), 1.2, delta=1 / SCALE)
        self.assertAlmostEqual(float(rewards[-1, 0]), 1.4, delta=1 / SCALE)
        self.assertEqual(rewards[:, 0].sum(), 2)

    def test_padding_and_batched_scan_match_online(self):
        rng = np.random.default_rng(7)
        hp = np.maximum(0, rng.uniform(50, 150, (1, 20)) - rng.uniform(0, 3, (128, 20)).cumsum(0))
        hp = hp.astype(np.float32)
        hp[:, 1] = 0
        present = np.arange(20) % 3 != 0
        teams = np.repeat([0, 1], 10)
        done = np.arange(127) == 126
        win = np.array([False, True])
        alive = hp > 0
        final, rewards, stats = self.run_episode(hp, win, present)
        state = init_reward(hp[0, :, None], alive[0], present, teams)
        self.assertFalse(state.mask[:, 1].any())
        online = jax.jit(reward_step)
        for t in range(len(done)):
            state, reward, metrics = online(state, hp[t + 1], alive[t + 1], done[t], win)
            np.testing.assert_array_equal(reward, rewards[t])
            for k in metrics:
                np.testing.assert_allclose(metrics[k], np.asarray(stats[k])[t], atol=1e-7)
        frames = np.pad(hp, ((0, 4), (0, 0)))
        args = (frames, frames > 0, present, teams, np.pad(done, (0, 4)), win, np.arange(131) < 127)
        batch = jax.jit(jax.vmap(replay))(*(np.stack([x, x]) for x in args))
        np.testing.assert_array_equal(batch[1][0, :127], rewards)
        np.testing.assert_array_equal(batch[1][:, 127:], 0)
        for actual, expected in zip(batch[0], final):
            np.testing.assert_allclose(actual[0], expected, atol=1e-7)

    def test_float32_reduction_order_is_independent_of_batch_and_jit_context(self):
        # Long, unequal, non-integer HP sequences expose one-tick changes from
        # reduction order and from fusing component products with their sums.
        rng = np.random.default_rng(42)
        hp = rng.uniform(200, 1000, (8, 1, 20)) - rng.uniform(0, 2, (8, 513, 20)).cumsum(1)
        hp = np.maximum(hp, 0).astype(np.float32)
        teams = np.repeat([0, 1], 10)
        present = np.ones(20, bool)
        done = np.arange(512) == 511
        win = np.array([False, True])
        valid = np.ones(512, bool)
        batched = jax.jit(jax.vmap(replay, in_axes=(0, 0, None, None, None, None, None)))
        _, rewards, stats = batched(hp, hp > 0, present, teams, done, win, valid)
        single = jax.jit(replay)
        for i, frames in enumerate(hp):
            _, actual, metrics = single(frames, frames > 0, present, teams, done, win, valid)
            np.testing.assert_array_equal(rewards[i], actual)
            for name in metrics:
                np.testing.assert_array_equal(stats[name][i], metrics[name])
        online = jax.jit(reward_step)
        state = init_reward(hp[0, 0], hp[0, 0] > 0, present, teams)
        issued = []
        for t, frame in enumerate(hp[0, 1:]):
            state, reward, _ = online(state, frame, frame > 0, done[t], win)
            issued.append(reward)
        np.testing.assert_array_equal(np.stack(issued), rewards[0])
