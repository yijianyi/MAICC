"""Task isolation, trace round trips and interrupted evaluation."""

import json
import os
import shutil
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch as th

from src.tabx_maicc.data import Trajectory
from src.tabx_maicc.eval_tools.inputs import EvalMemory
from src.tabx_maicc.eval_tools.options import options
from src.tabx_maicc.eval_tools.replay import compare, decode, step_view, verify
from src.tabx_maicc.eval_tools.scheduler import run_evaluation
from src.tabx_maicc.eval_tools.writer import Writer
from src.tabx_maicc.evaluate import TABXRollout, policy_details
from src.tabx_reward.spec import POSITIVE_ALIVE

REVISION = "f218a29009d53059cccb0c44ce358ef2ccc3d249"
CPU = th.device("cpu")


class TinyModel:
    def __init__(self):
        self.sizes = []

    def eval(self):
        pass

    def encode(self, x, a, post, alive):
        self.post = post.clone()
        return th.ones((*x.shape[:2], 4)), th.ones(x.shape[:2])

    def __call__(self, stage, *args):
        self.sizes.append(len(args[0]))
        return th.zeros(len(args[0]), 8)


def trajectory(n):
    return Trajectory(
        np.zeros((n, 1, 378), np.float32),
        np.zeros((n, 1), int),
        np.zeros(n, np.float32),
        np.arange(n) == n - 1,
        np.ones((n, 1), bool),
    )


def setup(root, mode="legacy", limit=3):
    model = TinyModel()
    config = {
        "tabx_reward_mode": mode,
        "episode_limit": limit,
        "k": 2,
        "max_return": 2,
        "min_return": 0,
        "n_candidates": 5,
        "n_embd": 4,
        "index_batch_episodes": 1,
        "return_weight": 1,
        "individual_return_weight": 1,
    }
    ep = trajectory(limit)
    records = SimpleNamespace(
        episodes=[SimpleNamespace(length=limit, columns=[0], task="130", h5=None)],
        load=lambda i: ep,
        steps=np.ones(limit, np.int64),
    )
    mem = EvalMemory(records, config, CPU, root, None, root / "index")
    mem.build(model)
    mem.open()
    return model, mem, config


def execute(root, env, plan, setup_args, parallel=1, detail=False, resume=False):
    opts = dict(
        options(
            SimpleNamespace(
                parallel_tasks=parallel, trace_level="full" if detail else "summary", dt_query_batch=2
            ),
            plan,
        ),
        seed_mode="custom",
    )
    with Writer(root, plan, opts, resume=resume) as w:
        result = run_evaluation(*setup_args, env, plan, opts, w, CPU, "ckpt", 2)
        w.progress([], "complete")
    return result[0], [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]


class VariableEnv:
    allies = tuple(range(10))
    idle = 7
    enemy_policy = "medium"

    def __init__(self):
        self.resets = []
        self.actions_seen = {}

    def reset(self, task, seed):
        self.task, self.seed = task, seed
        self.resets.append((task, seed))
        self.t = 0

    def observe(self):
        live = np.arange(10) < (0 if self.t == 1 else 3)
        return np.zeros((10, 378), np.float32), np.ones((10, 8), bool), live

    def actions(self, controlled):
        self.actions_seen[self.task, self.seed, self.t] = list(controlled.values())
        return controlled

    def step(self, actions):
        self.t += 1
        return 0.0, self.t == int(self.task), False, False


def test_isolation_and_resume(tmp_path):
    plan = {"tasks": [{"task": t, "seeds": [101, 102, 103, 104]} for t in ("3", "1", "2")]}
    args = setup(tmp_path)
    env = VariableEnv()
    _, rows = execute(tmp_path / "parallel", env, plan, args, 2)
    assert env.resets.index(("2", 101)) < env.resets.index(("3", 104))
    assert max(args[0].sizes) <= 2
    assert all(r["online_hits"] == 0 for r in rows if r["task_episode"] <= 2)
    assert any(r["online_hits"] > 0 for r in rows)
    assert all(actions == [7] * 10 for (_, _, t), actions in env.actions_seen.items() if t == 1)
    serial = VariableEnv()
    assert execute(tmp_path / "serial", serial, plan, args)[1] == rows
    assert serial.actions_seen == env.actions_seen
    assert not list(tmp_path.rglob("*.h5"))
    marker = tmp_path / "parallel/tasks/task-1/complete.json"
    data = json.loads(marker.read_text())
    data["seeds"].reverse()
    marker.write_text(json.dumps(data))
    env.resets.clear()
    assert execute(tmp_path / "parallel", env, plan, args, 2, resume=True)[1] == rows
    assert env.resets == [("1", seed) for seed in (101, 102, 103, 104)]


def test_mixed_lengths_and_invalid_sources(tmp_path):
    model, mem, _ = setup(tmp_path)
    short, long = trajectory(1), trajectory(3)
    short.rewards[0] = long.rewards[0] = 1
    mem.encode_episodes(model, [short, long], online_query=True)
    assert not model.post[0, 0].any() and model.post[1, 0, 0] == 1 and not model.post[1, 2].any()
    mem.sources = np.full((3, 2), 99)
    with pytest.raises(ValueError, match="sources.npy at t=1"):
        mem.offline_index(1)


def test_policy_and_decode():
    legal = np.array([[True, True, False]])
    draws = np.array([[0.3], [0.01]])
    for eps, expected in [(0, 1), (1, 0)]:
        d = policy_details(th.tensor([[0.0, 1.0, 99.0]]), legal, eps, draws)
        assert d["action"][0] == expected and d["model_probs"][0, 2] == 0
        assert d["behavior_probs"].sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        policy_details(th.zeros(1, 3), ~np.ones_like(legal), 0, draws)
    assert decode(np.arange(378), 19)["others"]["unit_00"]["relative_x"] == 16


def test_first_difference(tmp_path):
    files = []
    for i in range(2):
        path = tmp_path / f"{i}.h5"
        files.append(path)
        with h5py.File(path, "w") as h:
            row = {
                "task": "130",
                "task_episode": 1,
                "seed": 10,
                "episode_length": 52,
                "timeout": False,
                "win": True,
            }
            row["return"] = 2
            h["meta/json"] = json.dumps({"row": row, "unit_keys": [f"unit_{j:02d}" for j in range(20)]})
            acts = np.zeros((52, 20), int)
            acts[49, 12] = i
            h["decisions/actions"] = acts
    with h5py.File(files[0]) as a, h5py.File(files[1]) as b:
        assert compare(a, b)["actions"] == {
            "t": 49,
            "step": 50,
            "units": [{"unit": "unit_12", "left": 0, "right": 1}],
        }


def make_real_traces(tmp_path_factory):
    if not os.environ.get("TABX_TEST_TASK_BANK"):
        pytest.skip("Requires pinned TABX bank")
    pytest.importorskip("jax")
    tmp_path = tmp_path_factory.mktemp("real-tabx")
    plan = {
        "tabx_revision": REVISION,
        "physics": "default",
        "tasks": [{"task": t, "seeds": [4245212471, 101, 102]} for t in ("130", "657")],
    }
    env = TABXRollout(
        "TABX", os.environ["TABX_TEST_TASK_BANK"], plan, (10, 378, 8), 2, reward_mode=POSITIVE_ALIVE
    )
    args = setup(tmp_path, POSITIVE_ALIVE, 2)
    root = tmp_path / "parallel"
    _, rows = execute(root, env, plan, args, 2, True)
    _, summary = execute(tmp_path / "summary", env, plan, args, 2)
    assert [dict(r, trace_path=None) for r in rows] == summary
    _, serial = execute(tmp_path / "serial", env, plan, args, 1, True)
    for x, y in zip(rows, serial):
        with h5py.File(root / x["trace_path"]) as a, h5py.File(tmp_path / "serial" / y["trace_path"]) as b:
            assert verify(a) and verify(b)
            assert compare(a, b)["actions"] is None
            assert step_view(a, 0, 2)["step"] == 1
    return root, plan, rows


def test_real_tabx(tmp_path, real_traces):
    original, plan, rows = real_traces
    root = tmp_path / "copy"
    shutil.copytree(original, root)
    with h5py.File(root / rows[0]["trace_path"], "r+") as h:
        h["frames/obs_model"][0, 0, 0] += 0.25
    opts = dict(options(SimpleNamespace(trace_level="full"), plan), seed_mode="custom")
    with Writer(root, plan, opts, resume=True) as writer:
        assert list(writer.completed) == ["657"]


def test_write_failure_and_unfinished_task(tmp_path):
    plan = {"tasks": [{"task": "2", "seeds": [101, 102]}]}
    opts = dict(options(None, plan), seed_mode="custom")

    def fail():
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"), Writer(tmp_path, plan, opts) as w:
        w.pending.append(w.pool.submit(fail))
        w.check(drain=True)
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "failed"
    partial = tmp_path / "tasks/task-2/trace.h5.partial"
    partial.write_bytes(b"interrupted")
    env = VariableEnv()
    _, rows = execute(tmp_path, env, plan, setup(tmp_path), resume=True)
    assert env.resets == [("2", 101), ("2", 102)]
    assert len(rows) == 2 and len(list((tmp_path / "incomplete").rglob("*.partial"))) == 1


def test_twelve_slots_keep_all_six_hundred_episodes(tmp_path, monkeypatch):
    from src.tabx_maicc.eval_tools.protocol import FULL_SEEDS, FULL_TASKS
    from src.tabx_maicc.memory import Memory

    class OneStep(VariableEnv):
        def step(self, actions):
            return 0.0, True, False, False

    inserted = []
    original = Memory.insert

    def remember(memory, model, ep):
        inserted.append(len(memory.online))
        original(memory, model, ep)

    monkeypatch.setattr(Memory, "insert", remember)
    env = OneStep()
    plan = {"tasks": [{"task": t, "seeds": list(FULL_SEEDS)} for t in FULL_TASKS]}
    result, rows = execute(tmp_path, env, plan, setup(tmp_path), parallel=12)
    assert result["episodes"] == 600 and len(inserted) == 570
    assert inserted.count(0) == 30 and max(inserted) == 18
    assert env.resets[:12] == [(t, 101) for t in FULL_TASKS[:12]]
    assert [(r["task"], r["seed"]) for r in rows] == [(t, s) for t in FULL_TASKS for s in FULL_SEEDS]
    assert rows[19]["sampling_probability"] == pytest.approx(0.001 ** (19 / 20))


def test_named_index_and_structure(tmp_path):
    _, memory, config = setup(tmp_path)
    dest = tmp_path / "width-4/existing"
    dest.parent.mkdir()
    memory.path.rename(dest)
    cache = tmp_path / "cache/index"

    def open_memory(version):
        return EvalMemory(memory.records, config, CPU, tmp_path, version, cache)

    with pytest.raises(ValueError):
        open_memory("../existing")
    assert open_memory("missing").path == cache
    reader = open_memory("existing")
    reader.open()
    assert reader.path == dest and reader.index_source == "training" and not cache.exists()
    np.save(dest / "offsets.npy", np.arange(1, 5))
    with pytest.raises(ValueError, match="offsets"):
        reader.open()


@pytest.mark.parametrize("dtype", ["bool", "float32", "float64", "int32", "int64", "uint8", "uint32", "uint64"])
def test_trace_fill(tmp_path, dtype):
    from src.tabx_maicc.eval_tools.inference import scatter
    from src.tabx_maicc.eval_tools.writer import columns

    data = {}
    dt = np.dtype(dtype)
    fill = {"b": False, "u": 0, "i": -1, "f": np.nan}[dt.kind]
    value = np.iinfo(dt).max if dt.kind == "u" else 1
    values = np.array([[value, 0]], dt)
    scatter(data, "optional", [2], values)
    assert data["optional"].dtype == dt
    np.testing.assert_array_equal(data["optional"][2], values[0])
    np.testing.assert_array_equal(data["optional"][0], np.full(2, fill, dt))
    if dtype == "uint8":
        np.testing.assert_array_equal(np.unpackbits(data["optional"][2]), [1] * 8 + [0] * 8)
    with h5py.File(tmp_path / "test.h5", "w") as h:
        columns(h, [dict(data, required=values), {"required": values}])
        assert h["optional"].dtype == h["required"].dtype == dt
        np.testing.assert_array_equal(h["optional"][1], np.full((10, 2), fill, dt))
        np.testing.assert_array_equal(h["required"][:], np.stack([values, values]))


def test_required_step_fields(tmp_path):
    from src.tabx_maicc.eval_tools.writer import write_episode

    with pytest.raises(ValueError, match="t=0.*rng/step_key"):
        write_episode(tmp_path / "trace.h5", {}, [], [{}], [], {}, tmp_path / "contexts.h5")


def test_attack_opportunities():
    from src.tabx_maicc.eval_tools.fields import attack_masks
    from src.tabx_maicc.eval_tools.report import attack_summary

    targets = np.ones((7, 20), bool)
    targets[:, :10] = False
    targets[0] = False
    legal = np.ones((7, 8), bool)
    legal[1, 4] = False
    masks = attack_masks([1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 0, 0], targets, legal, [4, 0, 0, 4, 4, 4, 4])
    assert {k: int(v.sum()) for k, v in masks.items()} == {
        "attack_ready": 3,
        "target_in_range": 3,
        "attack_cooldown_blocked": 1,
        "attack_opportunity": 2,
        "attack_when_available": 1,
    }

    def row(n, blocked, chosen):
        return {
            "target_in_range": n + blocked,
            "attackable": n + blocked,
            "attack_ready": n,
            "attack_opportunity": n,
            "attack_cooldown_blocked": blocked,
            "attack_when_available": chosen,
        }

    assert attack_summary([row(12, 116, 12), row(3, 0, 0)])["attack_select_rate"] == 0.8
    assert attack_summary([row(0, 1, 0)])["attack_select_rate"] is None
    old = attack_summary([row(12, 0, 9), {"attackable": 3, "attack_when_available": 1}])
    assert old["attack_select_rate"] is None and old["attack_covered_episodes"] == 1
    with pytest.raises(ValueError):
        attack_summary([row(1, 0, 2)])


def test_restore_incompatible_prng(tmp_path, real_traces, monkeypatch):
    from src.tabx_maicc.eval_tools import trace_checks

    original, plan, rows = real_traces
    root = tmp_path / "copy"
    shutil.copytree(original, root)

    def incompatible(*args):
        raise trace_checks.PRNGCompatibilityError("incompatible runtime")

    monkeypatch.setattr(trace_checks, "verify_keys", incompatible)
    opts = dict(options(SimpleNamespace(trace_level="full"), plan), seed_mode="custom")
    with pytest.raises(trace_checks.PRNGCompatibilityError, match="task=130"):
        Writer(root, plan, opts, resume=True)
    assert not (root / "incomplete").exists()
    assert (root / rows[0]["trace_path"]).is_file()
