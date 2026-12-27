"""Replace only the issued team rewards of the pinned, unflipped TABX environment."""

import jax.numpy as jnp

from src.tabx_reward.core import init_reward, reward_step


def extract_status(env_state, unit_keys):
    units = [env_state["state"][name] for name in unit_keys]
    hp = jnp.stack([u.status.health for u in units]).reshape(-1)
    alive = jnp.stack([u.status.is_alive for u in units]).reshape(-1)
    present = ~jnp.stack([u.status.is_disabled for u in units]).astype(bool).reshape(-1)
    teams = jnp.stack([u.team for u in units]).reshape(-1)
    return hp, alive, present, teams


def _native(env_state):
    return {k: v for k, v in env_state.items() if k != "positive_alive"}


class TABXPositiveAliveWrapper:
    def __init__(self, env):
        if isinstance(env, TABXPositiveAliveWrapper):
            raise ValueError("TABX positive_alive_v1 wrapper already installed")
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, key, env_params):
        obs, native = self.env.reset(key, env_params)
        # The cached parsed_state predates TABX reset zone effects.
        reward_state = init_reward(*extract_status(native, self.unit_keys))
        return obs, {**native, "positive_alive": reward_state}

    def step(self, key, env_state, actions):
        previous = env_state["positive_alive"]
        obs, native, native_rewards, dones, info = self.env.step(key, _native(env_state), actions)
        hp, alive, present, _ = extract_status(native, self.unit_keys)
        nxt, rewards, stats = reward_step(previous, hp, alive, dones["__all__"], info["is_win"])
        finite = jnp.all(~present | (jnp.isfinite(previous.hp0) & jnp.isfinite(hp)))
        valid = finite & jnp.all(previous.mask.any(axis=1)) & jnp.isfinite(rewards).all()
        return (obs, {**native, "positive_alive": nxt}, rewards, dones,
                {**info, **stats, "reward_inputs_valid": valid, "native_reward": native_rewards,
                 "native_done_reward": info.get("done_reward", jnp.zeros_like(native_rewards))})

    def get_avail_actions(self, env_state):
        return self.env.get_avail_actions(_native(env_state))
