"""Fixed-width CPU vmap. Padding duplicates a pure call and never updates a slot."""

from functools import lru_cache

import numpy as np

from ..data import preprocess_obs


def diagnostic(env):
    from src.tabx.heuristic_policy.algorithm import (
        ParsedObservation,
        get_discrete_action,
    )

    jax, jnp = env.jax, env.jnp

    def one(key, obs, target, physics):
        parsed = ParsedObservation.from_obs(obs, env.env.num_agents, env.env.max_n_zone)
        rule, visible, nxt = get_discrete_action(env.enemy_params, parsed, physics, target)
        rule = jnp.where((visible & parsed.other.is_attackable).any() & ~parsed.own.is_on_cooldown, 4, rule)
        candidate = jax.random.choice(key, jnp.array([0, 1, 2, 3, 6, 5]))
        random = jax.random.bernoulli(key, env.enemy_params.epsilon)
        return rule.reshape(()), candidate, random, nxt

    return jax.jit(one)


@lru_cache(maxsize=2)
def compiled_batch(env, width):
    return EnvBatch(env, width)


class EnvBatch:
    def __init__(self, env, width):
        self.width = width
        self.native = hasattr(env, "jax")
        self.parallel = width > 1 and self.native
        if not self.native:
            return
        self.diagnose = diagnostic(env)
        if not self.parallel:
            return
        jax, jnp = env.jax, env.jnp
        self.jax = jax

        def enemies(keys, obs, targets, physics, active):
            def one(key, x, target, enabled):
                action, nxt = env.heuristic(
                    key, x, target, env.env.num_agents, env.env.max_n_zone, env.enemy_params, physics
                )
                return jnp.where(enabled, action.reshape(()), env.idle), jax.tree.map(
                    lambda x, y: jnp.where(enabled, x, y), nxt, target
                )

            return jax.vmap(one)(keys, obs, targets, active)

        self.functions = {
            name: jax.jit(jax.vmap(fn))
            for name, fn in {
                "reset": env.env.reset,
                "avail": env.env.get_avail_actions,
                "enemy": enemies,
                "step": env.env.step,
            }.items()
        }

    def apply(self, name, args):
        jax = self.jax
        padded = args + [args[0]] * (self.width - len(args))

        def stack(*values):
            if jax.dtypes.issubdtype(getattr(values[0], "dtype", np.dtype(float)), jax.dtypes.prng_key):
                return jax.numpy.stack(values)
            return np.stack(values)

        result = jax.device_get(self.functions[name](*jax.tree.map(stack, *padded)))
        return [jax.tree.map(lambda x, i=i: x[i], result) for i in range(len(args))]

    def reset(self, slots):
        if not self.parallel:
            for s in slots:
                s.env.reset(s.task, s.seed)
            return
        args = []
        for s in slots:
            e = s.env
            e.key, e.reset_key = e.jax.random.split(e.jax.random.key(s.seed))
            e.targets = {u: e.empty_target() for u in e.env.unit_keys}
            e.last_combat_stats = None
            args.append((e.reset_key, e.params[s.task]))
        for s, out in zip(slots, self.apply("reset", args)):
            s.env.obs, s.env.state = out

    def observe(self, envs):
        if not self.parallel:
            return [e.observe() for e in envs]
        results = []
        for e, avail in zip(envs, self.apply("avail", [(e.state,) for e in envs])):
            e.avail = avail
            obs = preprocess_obs(np.stack([e.obs[u] for u in e.allies]), e.scaling)
            results.append(
                (
                    obs,
                    np.stack([avail[u] for u in e.allies]).astype(bool),
                    np.array([e.is_active(u) for u in e.allies]),
                )
            )
        return results

    def actions(self, slots):
        if not self.parallel:
            return [s.env.actions(s.controlled) for s in slots]
        inputs = []
        for s in slots:
            e = s.env
            e.key, key = e.jax.random.split(e.key)
            e.enemy_keys = e.jax.random.split(key, len(e.env.unit_keys))[len(e.allies) :]
            e.old_targets = e.targets.copy()
            inputs.append(
                (
                    e.enemy_keys,
                    np.stack([e.obs[u] for u in e.enemies]),
                    e.jax.tree.map(lambda *x: np.stack(x), *[e.targets[u] for u in e.enemies]),
                    e.state["physics_params"],
                    np.array([e.is_active(u) for u in e.enemies]),
                )
            )
        results = []
        for s, (actions, targets) in zip(slots, self.apply("enemy", inputs)):
            e = s.env
            result = {u: np.int32(a) for u, a in s.controlled.items()}
            for i, u in enumerate(e.enemies):
                result[u] = np.int32(actions[i])
                e.targets[u] = e.jax.tree.map(lambda x, i=i: x[i], targets)
            results.append(result)
        return results

    def step(self, envs, actions):
        if not self.parallel:
            return [e.step(a) for e, a in zip(envs, actions)]
        inputs = []
        for e, a in zip(envs, actions):
            e.key, e.step_key = e.jax.random.split(e.key)
            inputs.append((e.step_key, e.state, a))
        return [e.accept_step(result) for e, result in zip(envs, self.apply("step", inputs))]
