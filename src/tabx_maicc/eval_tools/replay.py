"""Read portable TABX traces with NumPy and h5py. Key reconstruction and --verify-env require JAX."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import trace_checks as checks
from .fields import context_name
from .sources import annotate_sources, describe_source, read_run_inputs

__all__ = [
    "compare",
    "decode",
    "describe_source",
    "locate",
    "main",
    "meta",
    "read_run_inputs",
    "step_view",
    "verify",
    "verify_env",
]

_UNSET = object()


def meta(h):
    return json.loads(h["meta/json"][()])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(h, row=None, db=None, *, inputs=None, check_keys="auto", coverage=None, keys=None):
    if check_keys not in ("auto", "required"):
        raise ValueError("Unknown key check policy")
    m = meta(h)
    r = m["row"]
    status = {} if coverage is None else coverage
    try:
        _verify(h, m, row, db, inputs, status)
        try:
            checks.verify_keys(h, m, keys)
        except ModuleNotFoundError as exc:
            if exc.name != "jax" or check_keys == "required":
                raise
            status["rng_values"] = "skipped_no_jax"
        else:
            status["rng_values"] = "checked"
            status["prng_settings"] = "recorded" if "threefry_partitionable" in m else "local_defaults"
    except checks.PRNGCompatibilityError as exc:
        raise checks.PRNGCompatibilityError(
            f"task={r['task']} task_episode={r['task_episode']} seed={r['seed']}: {exc}"
        ) from exc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"task={r['task']} task_episode={r['task_episode']} seed={r['seed']}: {exc}") from exc
    return True


def _verify(h, m, row, db, inputs, status):
    r = m["row"]
    require(
        h.attrs["schema"] == m["schema"] == "tabx-eval-trace-v1" and (row is None or row == r),
        "Invalid trace metadata",
    )
    n = r["episode_length"]
    require(0 < n <= m["episode_limit"] <= 512, "Invalid length")
    width = len(m["reset_key"])
    shapes = {"rng/step_key": (n, width), "rng/enemy_keys": (n, len(m["enemy_keys"]), width)}
    if "rng/reset_key" in h or m.get("diagnostics_version", 1) >= 2:
        shapes["rng/reset_key"] = (width,)
    for path, shape in shapes.items():
        require(path in h and h[path].shape == shape and h[path].dtype == np.uint32, f"Invalid {path}")
    if "rng/reset_key" in h:
        checks.same("rng/reset_key", h["rng/reset_key"][:], m["reset_key"], exact=True)

    def check(name, obj):
        if (
            name != "rng/reset_key"
            and hasattr(obj, "shape")
            and name.split("/")[0] in ("frames", "decisions", "transitions", "retrieval", "rng")
        ):
            require(len(obj) == n + int(name.startswith("frames/")), f"Invalid length {name}")

    h.visititems(check)
    for key, shape in (("obs_raw", (20, 378)), ("obs_model", (10, 378)), ("avail_actions", (20, 8))):
        require(h["frames/" + key].shape == (n + 1, *shape), f"Invalid frames/{key}")
        h["frames/" + key][-1]
    t = h["transitions"]
    done = t["done"][:]
    require(
        np.array_equal(done, np.arange(n) == n - 1)
        and bool(t["timeout"][-1]) == r["timeout"]
        and np.array_equal(done & ~t["timeout"][:], t["terminated"][:]),
        "Invalid terminal flags",
    )
    reward = t["reward"][:]
    require(
        reward.shape == (n, 2)
        and sum(map(float, reward[:, 0])) == r["return"]
        and bool(t["is_win"][-1, 0]) == r["win"],
        "Outcome mismatch",
    )
    if r["reward_mode"] == "positive_alive_v1":
        require(
            (reward >= 0).all()
            and (r["return"] == 2 if r["win"] else 0 <= r["return"] <= 1)
            and np.array_equal(reward, t["info/dense_reward"][:] + t["info/done_reward"][:]),
            "Invalid positive reward",
        )
    actions = h["decisions/actions"][:]
    active = h["decisions/active"][:]
    require(
        active.dtype.kind == "b"
        and actions.dtype.kind in "iu"
        and actions.shape == active.shape == (n, 20)
        and ((0 <= actions) & (actions < 8)).all()
        and (actions[~active] == 7).all(),
        "Invalid actions",
    )
    valid = active[:, :10]
    cfg = checks.resolve_score_config(m, inputs)
    checks.verify_obs(h, m, n)
    checks.verify_decisions(h, m, active, actions)
    checks.verify_query_rtg(h, m, valid)
    require(int(valid.sum()) == r["queries"], "Query count mismatch")
    checks.same("retrieval/query/valid", h["retrieval/query/valid"][:], valid, exact=True)
    hit_count = 0
    if "retrieval/hits" in h:
        v = h["retrieval/hits/valid"][:]
        require(v.dtype.kind == "b" and v.shape == (*valid.shape, m["k"]), "Invalid hit mask")
        hit_count = int(v.sum())
        require(not v[~valid].any(), "Hits on inactive queries")
    require(hit_count == r["valid_hits"] == r["online_hits"] + r["offline_hits"], "Hit count mismatch")
    require(
        r["requested_slots"] == m["k"] * r["queries"] == hit_count + r["padding"], "Invalid retrieval counts"
    )
    seen = checks.verify_candidate_blocks(h, m, valid, cfg, inputs)
    status["score_weights"] = ("checked" if cfg else "unavailable") if seen else "not_applicable"
    status["source_table"] = (
        ("checked" if inputs and "episodes" in inputs else "unavailable") if seen else "not_applicable"
    )
    status["contexts"] = ("checked" if db is not None else "unavailable") if hit_count else "not_applicable"
    ally = h["decisions/ally"]
    require(np.array_equal(valid, ally["decision_valid"][:]), "Invalid active mask")
    if valid.any():

        def get(k):
            return ally[k][:][valid]

        p = get("model_probs")
        legal = h["frames/avail_actions"][:-1, :10][valid]
        actual = actions[:, :10][valid]
        idx = np.arange(len(actual))
        require(
            legal[idx, actual].all()
            and (p[~legal] == 0).all()
            and (p >= 0).all()
            and np.allclose(p.sum(-1), 1),
            "Illegal policy",
        )
        logits = np.where(legal, get("logits"), -np.inf)
        greedy = logits.argmax(-1)
        expected = np.exp(logits - logits.max(-1, keepdims=True))
        require(
            np.allclose(expected / expected.sum(-1, keepdims=True), p, atol=1e-6), "Invalid model probabilities"
        )
        eps = r["sampling_probability"]
        require((get("epsilon") == eps).all() and (r["action_mode"] != "greedy" or eps == 0), "Invalid epsilon")
        draws = np.random.default_rng(np.random.SeedSequence([r["seed"], 1])).random((n, 2, 10))
        require(
            np.array_equal(draws, h["rng/action_draws"][:])
            and np.array_equal(get("u_branch"), draws[:, 0][valid])
            and np.array_equal(get("u_cdf"), draws[:, 1][valid]),
            "Invalid policy draws",
        )
        sampled = np.minimum((p.cumsum(-1) <= get("u_cdf")[:, None]).sum(-1), (legal * np.arange(8)).max(-1))
        branch = get("u_branch") < eps
        behavior = eps * p + (1 - eps) * np.eye(8)[greedy]
        require(
            np.array_equal(greedy, get("greedy"))
            and np.array_equal(sampled, get("sampled"))
            and np.array_equal(branch, get("branch"))
            and np.array_equal(actual, np.where(branch, sampled, greedy))
            and np.array_equal(actual, get("action"))
            and np.allclose(behavior, get("behavior_probs"))
            and np.allclose(p[idx, actual], get("selected_model_prob"))
            and np.allclose(behavior[idx, actual], get("selected_behavior_prob")),
            "Policy mismatch",
        )
    enemy = active[:, 10:]
    if enemy.any():
        g = h["decisions/enemy"]
        require(
            np.array_equal(
                np.where(g["is_random"][:], g["candidate"][:], g["rule"][:])[enemy], actions[:, 10:][enemy]
            ),
            "Enemy diagnostic mismatch",
        )
    if r["queries"]:
        g = h["retrieval/query"]
        require(np.array_equal(valid, g["valid"][:]), "Invalid query mask")
        history = g["history"][:][valid]
        require((history == r["task_episode"] - 1).all(), "Invalid online history")
        eligible = g["eligible"][:][valid]
        samples = g["draw"][:][valid]
        rng = np.random.default_rng(np.random.SeedSequence([r["seed"], 0]))
        require(
            np.isnan(samples[~eligible]).all()
            and np.array_equal(samples[eligible], rng.random(eligible.sum()))
            and np.array_equal(g["online"][:][valid], samples >= g["offline_probability"][:][valid]),
            "Invalid retrieval branch",
        )
        require(
            valid.sum() == r["queries"] and g["padding"][:][valid].sum() == r["padding"], "Query count mismatch"
        )
    if r["valid_hits"]:
        g = h["retrieval/hits"]
        v = g["valid"][:]
        require(
            v.sum() == r["valid_hits"] and (v & g["online"][:]).sum() == r["online_hits"], "Hit count mismatch"
        )
        require(
            np.array_equal(
                g["online"][:][v], np.broadcast_to(h["retrieval/query/online"][:][..., None], v.shape)[v]
            ),
            "Inconsistent hit source",
        )
        refs = set(
            zip(
                g["online"][:][v],
                g["source"][:][v],
                g["agent"][:][v],
                h["retrieval/query/context_lengths"][:][v],
            )
        )
        for on, src, agent, length in refs:
            require(
                0 <= agent < 10 and 0 <= src and (not on or src + 1 < r["task_episode"]),
                "Invalid context reference",
            )
            if db is not None:
                name = context_name(r["task"], on, src, agent)
                require(
                    name in db
                    and all(
                        len(db[name][k]) == length for k in ("obs", "actions", "alive", "terminated", "rewards")
                    ),
                    f"Missing context {name}",
                )
    return True


def decode(obs, i):
    from .fields import OTHER, OWN, ZONE

    return {
        "own": dict(zip(OWN, obs[:14])),
        "others": {
            f"unit_{(i + j + 1) % 20:02d}": dict(zip(OTHER, block))
            for j, block in enumerate(obs[14:318].reshape(19, 16))
        },
        "zones": [dict(zip(ZONE, block)) for block in obs[318:].reshape(10, 6)],
    }


def step_view(h, t, i, candidates=False, *, inputs=_UNSET):
    m = meta(h)
    require(0 <= t < m["row"]["episode_length"] and 0 <= i < 20, "Invalid step or unit")

    def group(name, index):
        if name not in h:
            return {}
        return {k: v[t, index] for k, v in h[name].items()}

    def state(f):
        return {
            k: h["frames/units/" + k][f, i]
            for k in (
                "transform/position",
                "transform/rotation",
                "status/health",
                "status/max_health",
                "status/is_alive",
                "status/cooldown",
            )
        }

    a = int(h["decisions/actions"][t, i])
    result = {
        "step": t + 1,
        "t": t,
        "unit": m["unit_keys"][i],
        "before": state(t),
        "after": state(t + 1),
        "action": m["action_names"][a],
        "obs": decode(h["frames/obs_raw"][t, i], i),
        "legal": h["frames/avail_actions"][t, i],
        "effects": group("transitions/units", i),
    }
    keys = m["unit_keys"]
    for field in ("visible", "attackable"):
        mask = h["frames/" + field][t, i].astype(bool).reshape(20)
        result[field + "_mask"] = mask
        result[field + "_units"] = [keys[j] for j in np.flatnonzero(mask) if j != i]
    hit = int(result["effects"]["hit_target"])
    require(-1 <= hit < len(keys), "Invalid hit_target")
    result.update(
        attack_legal=bool(result["legal"][m["action_names"].index("ATTACK")]),
        attack_target_raw=int(h["frames/attack_target_raw"][t, i]),
        hit_target=keys[hit] if hit >= 0 else None,
        reward=h["transitions/reward"][t],
        native_reward=h["transitions/native_reward"][t] if "transitions/native_reward" in h else None,
        reward_parts={k: v[t] for k, v in h.get("transitions/reward_parts", {}).items()},
    )
    if not h["decisions/active"][t, i]:
        result["decision"] = "无有效模型决策"
    elif i < 10:
        result.update(
            model_input=h["frames/obs_model"][t, i],
            ally=group("decisions/ally", i),
            query=group("retrieval/query", i),
            hits=group("retrieval/hits", i),
        )
        if candidates:
            result["candidates"] = group("retrieval/candidates", i)
        if inputs is _UNSET:
            inputs = read_run_inputs(h.filename, m)
        for field in ("hits", "candidates"):
            if field in result:
                annotate_sources(result[field], result["query"], inputs, m["row"], hits=field == "hits")
    else:
        result.update(
            epsilon=m["enemy_epsilon"],
            enemy=group("decisions/enemy", i - 10),
            key=h["rng/enemy_keys"][t, i - 10],
        )
    return result


def compare(a, b, atol=1e-6, rtol=1e-5):
    x, y = meta(a)["row"], meta(b)["row"]
    require(all(x[k] == y[k] for k in ("task", "seed", "task_episode")), "Different battles")
    n = min(x["episode_length"], y["episode_length"])
    result = {"task": x["task"], "episode": x["task_episode"], "seed": x["seed"], "atol": atol, "rtol": rtol}
    state_paths = set()
    for h in (a, b):
        if "frames" in h:

            def collect(name, obj):
                if hasattr(obj, "shape") and name not in ("obs_raw", "obs_model", "avail_actions"):
                    state_paths.add("frames/" + name)

            h["frames"].visititems(collect)
    for label, paths in {
        "inputs": [
            "frames/obs_raw",
            "frames/obs_model",
            "frames/avail_actions",
            "retrieval/hits/source",
            "retrieval/hits/agent",
            "retrieval/query/rtg",
        ],
        "probabilities": ["decisions/ally/model_probs"],
        "states": sorted(state_paths),
    }.items():
        first = None
        for path in paths:
            if path not in a or path not in b:
                if (path in a) != (path in b):
                    first = {"t": 0, "path": path, "missing": True}
                continue
            stop = n + int(path.startswith("frames/"))
            left, right = a[path][:stop], b[path][:stop]
            if left.shape != right.shape:
                first = {"t": 0, "path": path, "shapes": [left.shape, right.shape]}
                break
            floating = left.dtype.kind == "f"
            equal = np.isclose(left, right, atol=atol, rtol=rtol, equal_nan=True) if floating else left == right
            if not equal.all():
                idx = tuple(np.unravel_index((~equal).argmax(), equal.shape))
                if first is None or idx[0] < first["t"]:
                    u, v = left[idx], right[idx]
                    first = {
                        "t": int(idx[0]),
                        "path": path,
                        "index": list(map(int, idx)),
                        "left": u,
                        "right": v,
                    }
                    if floating:
                        first.update(
                            absolute=abs(float(u) - float(v)),
                            relative=abs(float(u) - float(v)) / max(1e-30, abs(float(v))),
                        )
        result[label] = first
    left, right = a["decisions/actions"][:n], b["decisions/actions"][:n]
    diff = left != right
    result["action_difference_rate"] = float(diff.mean())
    result["actions"] = None
    if diff.any():
        t = int(np.flatnonzero(diff.any(1))[0])
        result["actions"] = {
            "t": t,
            "step": t + 1,
            "units": [
                {"unit": meta(a)["unit_keys"][i], "left": int(left[t, i]), "right": int(right[t, i])}
                for i in np.flatnonzero(diff[t])
            ],
        }
    elif x["episode_length"] != y["episode_length"]:
        result["actions"] = {"t": n, "step": n + 1, "reason": "different lengths"}
    result["outcome"] = {
        k: [x[k], y[k]] for k in ("episode_length", "win", "return", "timeout") if x[k] != y[k]
    }
    return result


def locate(root, task, episode):
    progress = root / "progress.json"
    if progress.exists():
        directory = root / json.loads(progress.read_text())["directory"]
        files = [directory / "episodes.jsonl"]
    else:
        files = list(root.rglob("episodes.jsonl"))
    require(len(files) == 1, "Expected a single run with episodes.jsonl")
    directory = files[0].parent
    rows = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
    rows = [r for r in rows if str(r["task"]) == task]
    require(1 <= episode <= len(rows), "Unknown task or episode")
    row = rows[episode - 1]
    index = directory / "trace_index.jsonl"
    path = None
    if index.exists():
        for line in index.read_text().splitlines():
            entry = json.loads(line)
            if (entry["task"], entry["task_episode"]) == (task, episode):
                require(entry["seed"] == row["seed"], "Inconsistent trace index")
                if entry["selected"]:
                    path = directory / entry["path"]
                break
    return path, row, [(r.get("task_episode", n), r["seed"]) for n, r in enumerate(rows[:episode], 1)]


def verify_env(h, *, keys_checked=False):
    if not keys_checked:
        checks.verify_keys(h, meta(h))
    import subprocess

    import jax
    import jax.numpy as jnp

    import src

    m = meta(h)
    repo = Path(__file__).resolve().parents[3] / "TABX"
    require(
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        == m["tabx_revision"],
        "TABX revision differs",
    )
    src.__path__.insert(0, str(repo / "src"))
    from src.tabx.config import TABXConfig
    from src.tabx.physics.params import PhysicsParams
    from src.tabx.scenarios.scenario import VectorizedScenario, ZoneScenario
    from src.tabx.tabx import TABX

    env = TABX(TABXConfig(max_n_ally=10, max_n_enemy=10, max_n_zone=10), max_episode_steps=m["episode_limit"])
    if m["row"]["reward_mode"] == "positive_alive_v1":
        from ..reward_wrapper import TABXPositiveAliveWrapper

        env = TABXPositiveAliveWrapper(env)
    params = {}
    for name, cls in {
        "scenario": VectorizedScenario,
        "zone_scenario": ZoneScenario,
        "physics_params": PhysicsParams,
    }.items():
        params[name] = cls(
            **{
                k.split("/")[-1]: jnp.asarray(v, dtype=m.get("dtypes", {}).get(k))
                for k, v in m["parameters"].items()
                if k.startswith("task/" + name + "/")
            }
        )

    def key(data):
        return jax.random.wrap_key_data(jnp.asarray(data, dtype=jnp.uint32), impl=m["prng"])

    obs, state = jax.jit(env.reset)(key(m["reset_key"]), params)
    step = jax.jit(env.step)
    for t in range(m["row"]["episode_length"] + 1):
        raw = np.stack([obs[u] for u in env.unit_keys])
        require(
            np.allclose(raw, h["frames/obs_raw"][t], atol=1e-6, rtol=1e-5, equal_nan=True),
            f"Observation mismatch frame {t}",
        )
        for field, getter in (
            ("status/health", lambda u: u.status.health),
            ("transform/position", lambda u: u.transform.position),
            ("status/is_alive", lambda u: u.status.is_alive),
        ):
            value = np.stack([getter(state["state"][u]) for u in env.unit_keys])
            require(
                np.allclose(value, h["frames/units/" + field][t], atol=1e-6, rtol=1e-5, equal_nan=True),
                f"State mismatch {field} frame {t}",
            )
        if t == m["row"]["episode_length"]:
            break
        actions = dict(zip(env.unit_keys, h["decisions/actions"][t]))
        obs, state, reward, dones, info = step(key(h["rng/step_key"][t]), state, actions)
        require(
            np.allclose(reward, h["transitions/reward"][t], atol=1e-6)
            and bool(dones["__all__"]) == h["transitions/done"][t]
            and np.array_equal(info["is_win"], h["transitions/is_win"][t])
            and bool(info["truncation"][0]) == h["transitions/timeout"][t],
            f"Transition mismatch t={t}",
        )


def show(value):
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [clean(x) for x in v]
        if isinstance(v, (np.ndarray, np.generic)):
            return clean(v.tolist())
        return None if isinstance(v, float) and not np.isfinite(v) else v

    print(json.dumps(clean(value), ensure_ascii=False, allow_nan=False, indent=2))


def main():
    import h5py

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--file", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--episode", type=int, default=1)
    parser.add_argument("--step", type=int)
    parser.add_argument("--unit")
    parser.add_argument("--event-type")
    parser.add_argument("--compare-run", type=Path)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-5)
    for name in ("events", "verify", "verify-env", "candidates"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    path = args.file
    if args.run:
        path, row, history = locate(args.run, args.task, args.episode)
    if args.compare_run:
        if not args.run:
            parser.error("--compare-run requires --run")
        other, second, prior = locate(args.compare_run, args.task, args.episode)
        if history != prior:
            parser.error("前置局序或种子不一致，不能逐步比较，请使用分阶段统计表")
        if not path or not other:
            print("缺少逐步记录")
            show(
                {
                    k: [row[k], second[k]]
                    for k in (
                        "win",
                        "return",
                        "episode_length",
                        "timeout",
                        "online_hit_ratio",
                        "valid_hits",
                        "offline_hits",
                        "online_hits",
                    )
                    if k in row and k in second
                }
            )
            return
        with h5py.File(path) as a, h5py.File(other) as b:
            result = compare(a, b, args.atol, args.rtol)
            show(result)
            diff = result["actions"]
            if diff and "units" in diff:
                i = meta(a)["unit_keys"].index(diff["units"][0]["unit"])
                show(
                    [
                        step_view(h, diff["t"], i, args.candidates, inputs=read_run_inputs(file, meta(h), root))
                        for h, file, root in ((a, path, args.run), (b, other, args.compare_run))
                    ]
                )
        return
    if not path:
        parser.error("缺少逐步记录，该局未选择 full 日志")
    with h5py.File(path) as h:
        m = meta(h)
        show(m["row"])
        i = m["unit_keys"].index(args.unit) if args.unit else None
        inputs = (
            read_run_inputs(path, m, args.run)
            if (args.step is not None and not args.events or args.verify or args.verify_env)
            else None
        )
        if args.events:
            for event in h["events"]:
                t, kind, unit, target, value = event
                if (
                    (args.step is None or t + 1 == args.step)
                    and (i is None or i in (unit, target))
                    and (not args.event_type or kind.decode() == args.event_type)
                ):
                    print(f"step={t + 1} t={t} {kind.decode()} unit={unit} target={target} value={value}")
        elif args.step is not None:
            show(step_view(h, args.step - 1, i or 0, args.candidates, inputs=inputs))
        if args.verify or args.verify_env:
            from contextlib import nullcontext

            status = {}
            db = path.parents[2] / "contexts.h5" if args.run else None
            with h5py.File(db) if db and db.exists() else nullcontext() as contexts:
                verify(
                    h,
                    row if args.run else None,
                    contexts,
                    inputs=inputs,
                    coverage=status,
                    check_keys="required" if args.verify_env else "auto",
                )
            if args.verify_env:
                verify_env(h, keys_checked=True)
                status["environment"] = "checked"
            show(status)
            print(
                "可用数据验证通过" if {"unavailable", "skipped_no_jax"} & set(status.values()) else "验证通过"
            )


if __name__ == "__main__":
    main()
