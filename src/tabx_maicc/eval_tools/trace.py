"""CPU snapshots taken on the actual decision boundary, before slot reuse."""

import numpy as np

from ..data import preprocess_obs
from .fields import ACTIONS, OTHER, OWN, SCHEMA, ZONE, attack_masks
from .inference import scatter


def leaves(jax, tree):
    for path, value in jax.tree_util.tree_leaves_with_path(tree):
        name = "/".join(str(getattr(p, "name", getattr(p, "key", getattr(p, "idx", p)))) for p in path)
        yield name, np.asarray(value)


def parameters(e):
    if not hasattr(e, "jax"):
        return {}
    return {k: v.tolist() for k, v in leaves(e.jax, {"tasks": e.params, "enemy": e.enemy_params})}


def metadata(s):
    from src.tabx.constants import ALL_UNIT_NAMES

    e = s.env
    return {
        "schema": SCHEMA,
        "diagnostics_version": 2,
        "min_return": float(s.memory.config["min_return"]),
        "return_weight": float(s.memory.config["return_weight"]),
        "individual_return_weight": float(s.memory.config["individual_return_weight"]),
        "n_candidates": int(s.memory.config["n_candidates"]),
        "query_agents": len(e.allies),
        "jax_version": e.jax.__version__,
        "threefry_partitionable": getattr(e.jax.config, "jax_threefry_partitionable", None),
        "unit_keys": e.env.unit_keys,
        "ally_keys": e.allies,
        "enemy_keys": e.enemies,
        "zone_keys": e.env.zone_keys,
        "action_names": ACTIONS,
        "unit_types": ["empty", *ALL_UNIT_NAMES],
        "tabx_revision": e.provenance["revision"],
        "scaling": e.scaling,
        "protocol_index": s.index,
        "fields": {"own": OWN, "other": OTHER, "zone": ZONE},
        "other_slots": [[(i + 1 + j) % 20 for j in range(19)] for i in range(20)],
        "reset_key": e.jax.random.key_data(e.reset_key).tolist(),
        "prng": str(e.jax.random.key_impl(e.key)),
        "retrieval_seed": [s.seed, 0],
        "action_seed": [s.seed, 1],
        "policy_kind": "heuristic",
        "model_probs_valid": False,
        "branches": {"-1": "forced_idle", "0": "greedy", "1": "sample"},
        "enemy_epsilon": float(np.asarray(e.enemy_params.epsilon).item()),
        "episode_limit": s.memory.config["episode_limit"],
        "k": s.memory.config["k"],
        "max_return": s.memory.config["max_return"],
        "index_source": getattr(s.memory, "index_source", "custom"),
        "dtypes": {k: str(v.dtype) for k, v in leaves(e.jax, {"task": e.params[s.task]})},
        "parameters": {
            k: v.tolist() for k, v in leaves(e.jax, {"task": e.params[s.task], "enemy": e.enemy_params})
        },
    }


def frame(e, detail, model_obs=None):
    state = e.state["state"]
    gm = state["game_manager"]
    units = e.env.unit_keys
    f = {
        "visible": np.asarray(gm.visible_matrix).reshape(20, 20),
        "attackable": np.asarray(gm.attackable_matrix).reshape(20, 20),
        "attack_target_raw": np.asarray(gm.attack_target).reshape(20),
    }
    for name in ("health", "is_alive", "is_disabled", "attack_type", "unit_id"):
        f["units/status/" + name] = np.stack([np.asarray(getattr(state[u].status, name)) for u in units])
    if not detail:
        return f
    f["obs_raw"] = np.stack([np.asarray(e.obs[u]) for u in units])
    f["obs_model"] = (
        model_obs.copy() if model_obs is not None else preprocess_obs(f["obs_raw"][:10].copy(), e.scaling)
    )
    f["world_state"] = np.asarray(e.obs["world_state"])
    f["relative_xy"] = np.asarray(gm.distance_matrix).reshape(20, 20, 2)
    f["avail_actions"] = np.stack([np.asarray(e.avail[u], bool) for u in units])
    for prefix, keys in (("units", units), ("zones", e.env.zone_keys)):
        stacked = e.jax.tree.map(lambda *x: np.stack(x), *[state[u] for u in keys])
        for name, value in leaves(e.jax, stacked):
            f[prefix + "/" + name] = value
    other = {
        **e.state,
        "state": {k: v for k, v in state.items() if k not in units and k not in e.env.zone_keys},
    }
    for name, value in leaves(e.jax, other):
        f["native_state/" + name] = value
    positions = f["units/transform/position"].reshape(20, 2)
    centers = f["zones/ellipse/position"].reshape(10, 2)
    axes = f["zones/ellipse/axes"].reshape(10, 2)
    f["in_zone"] = (((positions[:, None] - centers) / np.where(axes > 0, axes, 1)) ** 2).sum(-1) <= 1
    f["in_zone"] &= f["zones/zone_type"].reshape(10) != 0
    return f


def unit(f, name):
    return f["units/status/" + name].reshape(-1)


def active(f):
    return unit(f, "is_alive").astype(bool) & ~unit(f, "is_disabled").astype(bool)


def before_step(s, actions, batch):
    e = s.env
    if not batch.native:
        return
    s.before = frame(e, s.detail, s.ep.obs[-1])
    s.actual = np.array([int(actions[u]) for u in e.env.unit_keys], np.int32)
    if s.t == 0:
        s.initial = unit(s.before, "unit_id").tolist()
    s.enemy_counts.update(map(int, s.actual[10:][active(s.before)[10:]]))
    if not s.detail:
        return
    s.frames.append(s.before)
    d = s.step_data
    d["decisions/actions"] = s.actual
    d["decisions/active"] = active(s.before)
    d["decisions/ally/decision_valid"] = active(s.before)[:10]
    d["decisions/enemy/decision_valid"] = active(s.before)[10:]
    d["decisions/enemy/action"] = s.actual[10:]
    d["retrieval/query/valid"] = active(s.before)[:10]
    d["retrieval/query/shortage"] = d.get("retrieval/query/padding", np.zeros(10, int)) > 0
    d["rng/action_draws"] = s.draws
    d["rng/enemy_keys"] = np.asarray(e.jax.random.key_data(e.enemy_keys))
    for i, u in enumerate(e.enemies):
        old, new = e.old_targets[u], e.targets[u]
        for side, target in (("before", old), ("after", new)):
            for name in ("abs_position", "ever_visible"):
                scatter(d, f"decisions/enemy/{side}_{name}", [i], [np.asarray(getattr(target, name))])
        if not e.is_active(u):
            continue
        rule, candidate, random, nxt = batch.diagnose(e.enemy_keys[i], e.obs[u], old, e.state["physics_params"])
        if (
            int(candidate if bool(random) else rule) != s.actual[i + 10]
            or not np.allclose(nxt.abs_position, new.abs_position, equal_nan=True)
            or not np.array_equal(nxt.ever_visible, new.ever_visible)
        ):
            raise ValueError(f"Enemy diagnostic mismatch {s.task} t={s.t} unit={u}")
        for name, value in {"rule": int(rule), "candidate": int(candidate), "is_random": bool(random)}.items():
            scatter(d, "decisions/enemy/" + name, [i], [value])


def after_step(s, done, timeout):
    e = s.env
    if not hasattr(e, "transition"):
        return
    rewards, dones, info = e.transition
    old = s.before
    if done and s.detail:
        e.avail = e.avail_fn(e.state)
    new = frame(e, done and s.detail)
    target = old["attack_target_raw"].astype(int)
    attacking = np.asarray(info["is_attacking"], bool).reshape(20)
    damage = np.asarray(info["damage_dealt"]).reshape(20)
    hit = attacking & old["attackable"][np.arange(20), target].astype(bool)
    targets = np.where(hit, target, -1)
    death = active(old) & ~unit(new, "is_alive").astype(bool)
    delta = unit(new, "health") - unit(old, "health")
    attack = (s.actual == 4) & active(old)
    healing = unit(old, "attack_type") == 1
    possible = old["attackable"].any(1) & active(old)
    ally = slice(0, len(e.allies))
    masks = attack_masks(
        active(old)[ally],
        unit(old, "attack_type")[ally],
        old["attackable"][ally, :],
        s.available,
        s.actual[ally],
    )
    for name, mask in masks.items():
        s.stats[name] += int(mask.sum())
    s.stats["attackable"] += int(masks["target_in_range"].sum())
    for name, mask in {
        "misses": attack & ~hit & ~healing,
        "heal_attempts": attack & healing,
        "heal_misses": attack & healing & ~hit,
        "hits": hit & ~healing,
        "heals": hit & healing,
    }.items():
        s.stats[name] += int(mask[:10].sum())
    opposing = np.arange(20)[:, None] // 10 != np.arange(20) // 10
    contact = (old["visible"] & opposing).any(1) & active(old)
    for name, mask in (
        ("contact", contact),
        ("attackable", possible),
        ("attack", attack),
        ("hit", hit & ~healing),
        ("heal", hit & healing),
        ("death", death),
    ):
        if mask.any() and name not in s.first:
            s.first[name] = s.t + 1
            if s.detail and name in ("contact", "attackable"):
                s.events.append((s.t, name, int(np.flatnonzero(mask)[0]), -1, 0.0))
        if s.detail and name not in ("contact", "attackable"):
            for i in np.flatnonzero(mask):
                s.events.append(
                    (
                        s.t,
                        name,
                        i,
                        targets[i] if name != "death" else -1,
                        damage[i] if name != "death" else delta[i],
                    )
                )
    if not s.detail:
        return
    if done:
        s.frames.append(new)
        s.events.append((s.t, "timeout" if timeout else "done", -1, -1, float(np.asarray(info["is_win"])[0])))
    else:
        positions = np.stack([e.state["state"][u].transform.position for u in e.env.unit_keys]).reshape(20, 2)
        axes = old["zones/ellipse/axes"].reshape(10, 2)
        centers = old["zones/ellipse/position"].reshape(10, 2)
        new["in_zone"] = (
            (((positions[:, None] - centers) / np.where(axes > 0, axes, 1)) ** 2).sum(-1) <= 1
        ) & (old["zones/zone_type"].reshape(10) != 0)
    for i, z in np.argwhere(new["in_zone"] & ~old["in_zone"] & active(old)[:, None]):
        s.events.append((s.t, "zone_enter", i, z, 0.0))
    d = s.step_data
    d["rng/step_key"] = np.asarray(e.jax.random.key_data(e.step_key))
    for name, value in {
        "reward": rewards,
        "native_reward": info.get("native_reward", rewards),
        "done": done,
        "timeout": timeout,
        "terminated": done and not timeout,
        "is_win": info["is_win"],
        "unit_dones": [dones[u] for u in e.env.unit_keys],
    }.items():
        d["transitions/" + name] = np.asarray(value)
    for name, value in info.items():
        d["transitions/info/" + name] = np.asarray(value)
    for name, value in {
        "is_attacking": attacking,
        "damage_dealt": damage,
        "hit": hit,
        "hit_target": targets,
        "hp_delta": delta,
        "death": death,
    }.items():
        d["transitions/units/" + name] = value
    s.steps.append(d)
