"""Two-team, post-action positive_alive_v1 reward on fixed unit slots."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .spec import POSITIVE_ALIVE, resolve_spec


SPEC = resolve_spec(POSITIVE_ALIVE)
SCALE = 1 << SPEC["quantization_bits"]


class RewardState(NamedTuple):
    hp0: jax.Array
    mask: jax.Array
    min_hp: jax.Array
    ever_dead: jax.Array
    progress_raw: jax.Array
    progress_ticks: jax.Array
    component_sums: jax.Array


def _flat(x, dtype):
    return jnp.asarray(x, dtype=dtype).reshape(-1)


def init_reward(hp0, alive0, present0, teams):
    """Callers validate that each team has at least one initially live, enabled unit."""
    hp0 = _flat(hp0, jnp.float32)
    valid = _flat(present0, bool) & _flat(alive0, bool) & (hp0 > 0)
    mask = (jnp.arange(2)[:, None] == _flat(teams, jnp.int32)) & valid
    return RewardState(hp0, mask, hp0, jnp.zeros_like(valid), jnp.zeros(2, jnp.float32),
                       jnp.zeros(2, jnp.int32), jnp.zeros((3, 2), jnp.float32))


def reward_step(state, hp_after, alive_after, done, is_win_by_team):
    """Return the updated state, issued float32 rewards and per-team step statistics."""
    hp_after = _flat(hp_after, jnp.float32)
    live = _flat(alive_after, bool) & (hp_after > 0)
    hp = jnp.where(live, jnp.clip(hp_after, 0, state.hp0), 0)
    low = jnp.minimum(state.min_hp, hp)
    dead = state.ever_dead | (~live & state.mask.any(axis=0))

    def team_sum(values):
        masked = jnp.where(state.mask, values, 0)
        if values.dtype == jnp.bool_:
            return masked.sum(axis=1)
        # A general float reduction can change order between a single JIT step
        # and a batched scan. Sum in the fixed slot order in both computations.
        total = masked[:, 0]
        for i in range(1, masked.shape[1]):
            total = total + masked[:, i]
        return total

    counts = state.mask.sum(axis=1).astype(jnp.float32)
    totals = team_sum(state.hp0)
    # Reverse team order only for progress against the opponent.
    damage = (team_sum(state.min_hp - low) / totals)[::-1]
    kills = (team_sum(dead & ~state.ever_dead) / counts)[::-1]
    alive_fraction = team_sum(live) / counts
    hp_fraction = jnp.clip(team_sum(hp) / totals, 0, 1)
    survival = SPEC["alive_unit_weight"] * alive_fraction + SPEC["alive_hp_weight"] * hp_fraction
    progress = SPEC["progress_damage_weight"] * damage + SPEC["progress_kill_weight"] * kills
    # Materialize each nonnegative float32 term before addition so that XLA
    # cannot contract a different multiply-add in scan and standalone step.
    r_damage = jnp.maximum(0, SPEC["damage_reward"] * damage)
    r_kill = jnp.maximum(0, SPEC["kill_reward"] * kills)
    r_alive = jnp.maximum(0, SPEC["alive_reward"] * survival * progress)
    dense = r_damage + r_kill + r_alive

    # Round the cumulative amount, never each increment. Issued ticks are exact in float32.
    raw = jnp.clip(state.progress_raw + dense, 0, SPEC["dense_reward_max"])
    ticks = jnp.maximum(state.progress_ticks, jnp.rint(raw * SCALE).astype(jnp.int32))
    delta = ticks - state.progress_ticks
    won = jnp.asarray(done, dtype=bool).reshape(()) & _flat(is_win_by_team, bool)
    bonus = jnp.where(won, int(SPEC["max_return"] * SCALE) - ticks, 0)
    rewards = (delta + bonus).astype(jnp.float32) / SCALE
    components = state.component_sums + jnp.stack((r_damage, r_kill, r_alive))
    nxt = RewardState(state.hp0, state.mask, low, dead, raw, ticks, components)
    stats = {
        "damage_reward": r_damage, "kill_reward": r_kill, "alive_reward": r_alive,
        "dense_reward": delta.astype(jnp.float32) / SCALE,
        "done_reward": bonus.astype(jnp.float32) / SCALE,
        "cumulative_dense_reward": ticks.astype(jnp.float32) / SCALE,
        "alive_fraction": alive_fraction, "hp_fraction": hp_fraction, "deaths": team_sum(dead),
    }
    return nxt, rewards, stats


def replay(hp, alive, present0, teams, done, win, valid_step):
    """Scan T+1 frames and T transitions. Win labels may be [2] or [T, 2]."""
    initial = init_reward(hp[0], alive[0], present0, teams)
    wins = jnp.broadcast_to(win, (len(done), 2))

    def step(state, inputs):
        hp_t, alive_t, done_t, win_t, valid = inputs
        nxt, reward, stats = reward_step(state, hp_t, alive_t, done_t, win_t)
        nxt = jax.tree.map(lambda new, old: jnp.where(valid, new, old), nxt, state)
        issued = jax.tree.map(lambda x: jnp.where(valid, x, 0), (reward, stats))
        return nxt, issued

    final, (rewards, stats) = jax.lax.scan(step, initial, (hp[1:], alive[1:], done, wins, valid_step))
    return final, rewards, stats
