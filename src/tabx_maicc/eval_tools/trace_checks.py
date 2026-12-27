"""Independent checks of recorded decisions. Only key reconstruction needs JAX."""

from functools import lru_cache

import numpy as np

from .fields import attack_masks
from .sources import describe_source


class PRNGCompatibilityError(RuntimeError):
    """A different PRNG runtime must never cause restore to quarantine a task."""


def same(path, actual, expected, *, exact=False, mask=None, start=0, axes=("unit", "feature")):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise ValueError(f"{path} shape={a.shape}, expected={b.shape}")
    ok = a == b if exact else np.isclose(a, b, atol=1e-6, rtol=1e-5)
    if mask is not None:
        ok |= ~np.broadcast_to(mask, ok.shape)
    if ok.all():
        return
    idx = tuple(map(int, np.unravel_index((~ok).argmax(), a.shape)))
    where = f"index={idx}"
    if idx and not path.endswith("reset_key"):
        t = idx[0] + start
        where += f" frame={t}" if path.startswith("frames/") else f" t={t} step={t + 1}"
        where += "".join(f" {k}={v}" for k, v in zip(axes, idx[1:]))
    raise ValueError(f"{path} {where} expected={b[idx]!r} actual={a[idx]!r}")


def resolve_score_config(m, inputs=None):
    other = (inputs or {}).get("config", {})
    fields = ("min_return", "max_return", "return_weight", "individual_return_weight", "n_candidates", "k")
    strict = m.get("diagnostics_version", 1) >= 2
    cfg = {}
    for name in fields:
        if strict and name not in m:
            raise ValueError(f"Missing meta/{name}")
        if name in m and name in other and m[name] != other[name]:
            raise ValueError(f"Conflicting {name} in metadata and eval_inputs")
        if name in m or name in other:
            v = m.get(name, other.get(name))
            if type(v) not in (int, float) or not np.isfinite(v):
                raise ValueError(f"Invalid meta/{name}")
            if name in ("k", "n_candidates") and (type(v) is not int or v < 1):
                raise ValueError(f"Invalid meta/{name}")
            cfg[name] = v
    if strict:
        if m.get("query_agents") != len(m["ally_keys"]):
            raise ValueError("Invalid meta/query_agents")
        for key in ("scaling", "jax_version", "prng", "threefry_partitionable"):
            if key not in m:
                raise ValueError(f"Missing meta/{key}")
    if all(k in cfg for k in fields[:4]):
        if cfg["max_return"] <= cfg["min_return"]:
            raise ValueError("Invalid return range")
        return cfg
    return None


def verify_obs(h, m, n):
    scaling = m.get("scaling")
    if scaling is not None:
        scale = np.asarray(scaling["scale"], dtype=np.float32)
        if scale.shape != (378,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid meta/scaling/scale")
    for start in range(0, n + 1, 32):
        rows = slice(start, start + 32)
        expected = h["frames/obs_raw"][rows, :10].astype(np.float32)
        np.nan_to_num(expected, copy=False, nan=0, posinf=0, neginf=0)
        if scaling is not None:
            expected /= scale
        actual = h["frames/obs_model"][rows]
        same("frames/obs_model", actual, expected, start=start)
        if not np.isfinite(actual).all():
            raise ValueError(f"frames/obs_model non-finite at block {start}")


def verify_query_rtg(h, m, valid):
    if not valid.any():
        return
    rewards = h["transitions/reward"][:, 0].astype(np.float32)
    before = np.zeros_like(rewards)
    before[1:] = rewards[:-1].cumsum(dtype=np.float32)
    expected = np.broadcast_to((np.float32(m["max_return"]) - before)[:, None], valid.shape)
    same("retrieval/query/rtg", h["retrieval/query/rtg"][:], expected, mask=valid)


def verify_decisions(h, m, active, actions):
    def status(key):
        return h["frames/units/status/" + key][:-1].reshape(active.shape)

    live = status("is_alive").astype(bool) & ~status("is_disabled").astype(bool)
    same("decisions/active", active, live, exact=True)
    valid = active[:, :10]
    legal = h["frames/avail_actions"][:-1, :10]
    if legal.dtype.kind != "b" or active.dtype.kind != "b":
        raise ValueError("Invalid action mask dtype")
    if valid.any():
        raw = h["decisions/ally/logits"][:]
        if raw.shape != legal.shape or not np.isfinite(raw[valid]).all():
            raise ValueError("Invalid decisions/ally/logits")
        same("decisions/ally/legal", h["decisions/ally/legal"][:], legal, exact=True, mask=valid[..., None])
        same(
            "decisions/ally/masked_logits",
            h["decisions/ally/masked_logits"][:],
            np.where(legal, raw, -np.inf),
            exact=True,
            mask=valid[..., None],
            axes=("unit", "action"),
        )
    same("decisions/enemy/decision_valid", h["decisions/enemy/decision_valid"][:], active[:, 10:], exact=True)
    same("decisions/enemy/action", h["decisions/enemy/action"][:], actions[:, 10:], exact=True)
    if m["row"].get("attack_metrics_version") == 2:
        masks = attack_masks(
            valid, status("attack_type")[:, :10], h["frames/attackable"][:-1, :10, :], legal, actions[:, :10]
        )
        for name, mask in masks.items():
            same("row/" + name, m["row"][name], mask.sum(), exact=True)
        same("row/attackable", m["row"]["attackable"], masks["target_in_range"].sum(), exact=True)


@lru_cache(maxsize=8)
def _key_stream(limit, units, allies):
    import jax

    def step(master, _):
        master, root = jax.random.split(master)
        enemy = jax.random.split(root, units)[allies:]
        master, key = jax.random.split(master)
        return master, (jax.random.key_data(enemy), jax.random.key_data(key))

    @jax.jit
    def generate(master):
        master, reset = jax.random.split(master)
        _, (enemy, steps) = jax.lax.scan(step, master, None, length=limit)
        return jax.random.key_data(reset), enemy, steps

    return generate


def expected_keys(m):
    import jax

    partition = m.get("threefry_partitionable")
    if partition is not None and partition != getattr(jax.config, "jax_threefry_partitionable", None):
        raise PRNGCompatibilityError("PRNG settings differ: threefry_partitionable")
    try:
        master = jax.random.key(int(m["row"]["seed"]), impl=m["prng"])
        gen = _key_stream(m["episode_limit"], len(m["unit_keys"]), len(m["ally_keys"]))
        reset, enemy, steps = jax.device_get(gen(master))
    except (RuntimeError, ValueError, TypeError) as exc:
        raise PRNGCompatibilityError(
            f"Cannot reconstruct {m['prng']} with JAX {jax.__version__}: {exc}"
        ) from exc
    n = m["row"]["episode_length"]
    return reset, enemy[:n], steps[:n]


def verify_keys(h, m, keys=None):
    reset, enemy, steps = expected_keys(m) if keys is None else keys
    try:
        same("meta/reset_key", m["reset_key"], reset, exact=True)
        if "rng/reset_key" in h or m.get("diagnostics_version", 1) >= 2:
            same("rng/reset_key", h["rng/reset_key"][()], reset, exact=True)
        same("rng/enemy_keys", h["rng/enemy_keys"][:], enemy, exact=True)
        same("rng/step_key", h["rng/step_key"][:], steps, exact=True)
    except ValueError as exc:
        if keys is None:
            import jax

            if m.get("jax_version") != jax.__version__:
                raise PRNGCompatibilityError(
                    f"{exc}. Check JAX version and PRNG settings (recorded {m.get('jax_version')}, local {jax.__version__})"
                ) from exc
        raise


def expected_terms(similarity, team_return, individual, online, cfg, agents):
    lo = cfg["min_return"]
    span = cfg["max_return"] - lo
    a = (similarity + 1) / 2
    b = cfg["return_weight"] * (team_return - lo) / span
    c = np.zeros_like(b)
    score = a.copy()
    score += b
    if online:
        c = cfg["individual_return_weight"] * (individual * agents - lo) / span
        score += c
    return a, b, c, score


def verify_scores(c, keep, online, cfg, agents, start):
    for branch in (False, True):
        take = keep & (online[..., None] == branch)
        if not take.any():
            continue
        pos = np.argwhere(take)

        def col(name, take=take):
            return c[name][take]

        def check(name, ok, expected, pos=pos, col=col):
            if not ok.all():
                j = int((~ok).argmax())
                t, agent, rank = map(int, pos[j])
                raise ValueError(
                    f"retrieval/candidates/{name} t={start + t} step={start + t + 1} agent={agent} rank={rank} "
                    f"expected={expected[j] if isinstance(expected, np.ndarray) else expected} actual={col(name)[j]}"
                )

        for key in ("similarity", "team_return", "score"):
            check(key, np.isfinite(col(key)), "finite")
        if branch:
            check("individual", np.isfinite(col("individual")), "finite")
        if cfg is None:
            a = (col("similarity") + 1) / 2
            b = col("team_term")
            d = col("individual_term") if branch else np.zeros_like(b)
            terms = a, b, d, a + b + d
        else:
            terms = expected_terms(
                col("similarity"), col("team_return"), col("individual"), branch, cfg, agents
            )
        for name, expected in zip(("similarity_term", "team_term", "individual_term", "score"), terms):
            values = col(name)
            check(name, np.isfinite(values) & np.isclose(values, expected, atol=1e-6, rtol=1e-5), expected)


def verify_selection(c, hits, keep, count, online, start):
    """Match selected rows as multisets. Equal scores need no particular tie break."""
    chosen = c["selected"]
    same("retrieval/candidates/selected", chosen & keep, chosen, exact=True, start=start)
    same("retrieval/candidates/selected", chosen.sum(-1), count, exact=True, start=start)
    valid = hits["valid"]
    expected = np.arange(valid.shape[-1]) < count[..., None]
    same("retrieval/hits/valid", valid, expected, exact=True, start=start)
    same(
        "retrieval/hits/online",
        hits["online"],
        np.broadcast_to(online[..., None], valid.shape),
        mask=valid,
        exact=True,
        start=start,
    )
    minimum = np.where(chosen, c["score"], np.inf).min(-1)
    outside = np.where(keep & ~chosen, c["score"], -np.inf).max(-1)
    bad = (outside > minimum) & ~np.isclose(outside, minimum, atol=1e-6, rtol=1e-5)
    order = np.diff(np.where(valid, hits["score"], 0.0), axis=-1)
    bad |= ((order > 0) & valid[..., 1:]).any(-1)
    if bad.any():
        t, i = np.argwhere(bad)[0]
        raise ValueError(f"Invalid retrieval/hits/score ordering t={start + t} agent={i}")

    # Sort both sparse lists by query, source, agent and score, preserving duplicates.
    def sorted_indices(data, mask):
        t, i, j = np.nonzero(mask)
        order = np.lexsort((data["score"][mask], data["agent"][mask], data["source"][mask], i, t))
        return t[order], i[order], j[order]

    ci = sorted_indices(c, chosen)
    hi = sorted_indices(hits, valid)
    for key in (
        "source",
        "agent",
        "similarity",
        "team_return",
        "individual",
        "similarity_term",
        "team_term",
        "individual_term",
        "score",
        "selected",
    ):
        actual, expected = hits[key][hi], c[key][ci]
        ok = (
            actual == expected
            if actual.dtype.kind != "f"
            else np.isclose(actual, expected, atol=1e-6, rtol=1e-5)
        )
        if key == "individual":
            ok |= ~hits["online"][hi]
        if not ok.all():
            j = int((~ok).argmax())
            t, i, rank = (int(idx[j]) for idx in hi)
            raise ValueError(
                f"retrieval/hits/{key} t={start + t} agent={i} rank={rank} expected={expected[j]} actual={actual[j]}"
            )


def verify_candidate_blocks(h, m, valid, cfg, inputs=None):
    if not valid.any():
        return False
    row = m["row"]
    k = m["k"]
    query = h["retrieval/query"]
    pool = (cfg or {}).get("n_candidates", m.get("n_candidates"))
    fields = (
        "source",
        "agent",
        "similarity",
        "team_return",
        "individual",
        "similarity_term",
        "team_term",
        "individual_term",
        "score",
        "selected",
    )
    seen = False
    for start in range(0, len(valid), 32):
        sl = slice(start, start + 32)
        live = valid[sl]
        n = query["candidates"][sl]
        online = query["online"][sl]
        if (
            n.shape != live.shape
            or n.dtype.kind not in "iu"
            or online.dtype.kind != "b"
            or online.shape != live.shape
        ):
            raise ValueError("Invalid retrieval/query/candidates or online mask")
        if (n[live] < 0).any() or (pool is not None and (n[live] > pool).any()):
            raise ValueError(f"Invalid retrieval/query/candidates at block {start}")
        count = np.where(live, np.minimum(n, k), 0)
        same("retrieval/query/padding", query["padding"][sl], k - count, mask=live, exact=True, start=start)
        if "retrieval/candidates" not in h and not count.any():
            continue
        c = {key: h["retrieval/candidates/" + key][sl] for key in fields}
        width = c["score"].shape[-1]
        if pool is None:
            pool = width
        if (n[live] > width).any() or any(v.shape != (*live.shape, pool) for v in c.values()):
            raise ValueError("Invalid retrieval/candidates shape")
        keep = live[..., None] & (np.arange(width) < n[..., None])
        if c["selected"].dtype.kind != "b" or (c["selected"] & ~keep).any():
            raise ValueError("Invalid retrieval/candidates/selected")
        if not keep.any():
            continue
        seen = True
        ids, agents = c["source"], c["agent"]
        if ids.dtype.kind not in "iu" or agents.dtype.kind not in "iu":
            raise ValueError("Invalid retrieval/candidates source or agent dtype")
        bad = (ids < 0) | (agents < 0) | (agents >= 10) | (online[..., None] & (ids >= row["task_episode"] - 1))
        if inputs and "episodes" in inputs:
            bad |= ~online[..., None] & (ids >= len(inputs["episodes"]))
        if (bad & keep).any():
            t, i, j = np.argwhere(bad & keep)[0]
            raise ValueError(f"Invalid retrieval/candidates/source or agent t={start + t} agent={i} rank={j}")
        verify_scores(c, keep, online, cfg, len(m["ally_keys"]), start)
        hits = {
            key: h["retrieval/hits/" + key][sl]
            for key in (*fields, "valid", "online", "seed", "same_task_seed_hit")
        }
        if any(v.shape != (*live.shape, k) for v in hits.values()):
            raise ValueError("Invalid retrieval/hits shape")
        verify_selection(c, hits, keep, count, online, start)
        for t, i, j in zip(*np.nonzero(hits["valid"])):
            idx = t, i, j
            on = bool(online[t, i])
            src = describe_source(inputs, row, on, hits["source"][idx], hits["agent"][idx])
            if "seed" in src and src["seed"] != hits["seed"][idx]:
                raise ValueError(f"retrieval/hits/seed t={start + t} agent={i} rank={j}")
            if on or (inputs and "episodes" in inputs):
                matched = not on and src.get("task") == str(row["task"]) and src.get("seed") == row["seed"]
                if matched != hits["same_task_seed_hit"][idx]:
                    raise ValueError(f"retrieval/hits/same_task_seed_hit t={start + t} agent={i} rank={j}")
    return seen
