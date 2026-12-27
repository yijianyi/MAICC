import json
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest
from test_tabx_h5_records import collection

from src.tabx_maicc.eval_tools.inputs import EvalRecords
from src.tabx_maicc.eval_tools.options import options, selected
from src.tabx_maicc.eval_tools.protocol import (
    FULL_TASKS,
    build_eval_plan,
    verify_manifest,
)
from src.tabx_reward.spec import LEGACY


def make_splits(root, n=25):
    for kind, seeds in (("train", range(2**32 - n, 2**32)), ("validation", [42])):
        keys = [f"h5/{t}/half/001/seed-{s}" for t in FULL_TASKS for s in seeds]
        data = {"episodes": keys, "episodes_per_task": {t: len(seeds) for t in FULL_TASKS}}
        (root / f"{kind}_split.json").write_text(json.dumps(data))


def plan(root, **kwargs):
    return build_eval_plan(root, "full", "revision", SimpleNamespace(**kwargs))


def test_selection_and_manifest(tmp_path):
    make_splits(tmp_path)
    full, _ = plan(tmp_path, seed_mode="train")
    subset, manifest = plan(tmp_path, seed_mode="train", task_ids=["130", "23"])
    assert subset["tasks"] == [full["tasks"][0], full["tasks"][2]]
    assert all(len(set(c["seeds"])) == 20 and min(c["seeds"]) >= 2**31 for c in full["tasks"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert verify_manifest(tmp_path, subset, path) == manifest
    subset["tasks"][0]["seeds"].reverse()
    with pytest.raises(ValueError):
        verify_manifest(tmp_path, subset, path)
    standard, _ = plan(tmp_path, seed_start=201)
    assert standard["tasks"][3]["seeds"] == list(range(201, 221))
    opts = options(
        SimpleNamespace(trace_level="full", trace_tasks=["130"], trace_episodes=[20], parallel_tasks=50),
        standard,
    )
    assert (
        opts["slots"] == 30
        and selected(opts, "130", 20)
        and not selected(opts, "130", 1)
        and not selected(opts, "23", 20)
    )


@pytest.mark.parametrize(
    "args",
    [
        {"seed_mode": "train", "seed_start": 0},
        {"seed_start": 2**32 - 19},
        {"task_ids": ["23", "23"]},
        {"task_ids": ["999"]},
        {"parallel_tasks": 0},
        {"trace_level": "full", "trace_episodes": [0]},
        {"dt_query_batch": -1},
    ],
)
def test_invalid_options(tmp_path, args):
    make_splits(tmp_path)
    with pytest.raises(ValueError):
        plan(tmp_path, **args)


def test_seed_conflicts(tmp_path):
    make_splits(tmp_path, 19)
    with pytest.raises(ValueError, match="only 19"):
        plan(tmp_path, seed_mode="train")
    path = tmp_path / "validation_split.json"
    original = path.read_text()
    for number in (2**32, 2**32 - 1):
        path.write_text(original.replace("seed-42", f"seed-{number}"))
        with pytest.raises(ValueError):
            plan(tmp_path, seed_mode="train")


def test_unversioned_h5(tmp_path):
    file = collection(tmp_path / "train", [(2, 2, 1)])
    path = file.parent / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["shards"] = [{"path": file.name}]
    path.write_text(json.dumps(manifest))
    with h5py.File(file, "r+") as h:
        del h["episodes/seed"]
        h["episodes/seed"] = np.array([4245212471], np.uint32)
    with (
        patch("src.tabx_maicc.data.digest", side_effect=AssertionError),
        patch("src.tabx_maicc.h5_records.file_digest", side_effect=AssertionError),
    ):
        records = EvalRecords([tmp_path, file.parent], {"episode_limit": 2}, "behavior", LEGACY)
    assert records.metadata["episodes"] == ["h5/130/half/coach-a/seed-4245212471"]
    assert records.load(0).length == 2


def test_plan_only_needs_no_runtime_or_server_files(tmp_path, monkeypatch):
    import sys

    import eval_1206

    run = tmp_path / "training"
    checkpoint = run / "dt/checkpoints/00000001.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    make_splits(run)
    (run / "run.json").write_text(json.dumps({"config": {"seed": 0}}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_1206.py",
            "full",
            "--base",
            str(tmp_path),
            "--checkpoint",
            str(checkpoint),
            "--seed-mode",
            "train",
            "--parallel-tasks",
            "12",
            "--plan-only",
        ],
    )
    eval_1206.main()
    (path,) = (tmp_path / "eval").iterdir()
    checks = json.loads((path / "checks.json").read_text())
    assert checks["episodes"] == 600 and checks["eval_options"]["slots"] == 12
    assert checks["eval_options"]["trace_level"] == "full"
    assert {f.name for f in path.iterdir()} == {"checks.json", "protocol.json", "seed_manifest.json"}


def test_run_ownership_and_sources(tmp_path):
    from src.tabx_maicc.eval_tools.replay import read_run_inputs, describe_source
    from src.tabx_maicc.eval_tools.sources import annotate_sources

    row = {"task": "130", "task_episode": 3, "seed": 102}
    m = {"row": row, "run_id": "seed-x"}
    for tier in ("half", "full"):
        root = tmp_path / tier
        run = root / "width-64/k-2/seed-x"
        file = run / "traces/task-130/ep-003.h5"
        file.parent.mkdir(parents=True)
        file.touch()
        table = {
            "episodes": [f"h5/130/{tier}/0001/seed-9", "npy/raw"],
            "protocol": {"tasks": [{"task": "130", "seeds": [0, 101, 102]}]},
        }
        (root / "eval_inputs.json").write_text(json.dumps(table))
        (root / "progress.json").write_text(json.dumps({"directory": str(run.relative_to(root))}))
        assert (
            read_run_inputs(file, m, root) == read_run_inputs(file, m, run) == read_run_inputs(file, m) == table
        )
        assert describe_source(table, row, False, 0, 1)["tier"] == tier
        assert describe_source(table, row, False, 1, 0)["episode_key"] == "npy/raw"
        assert describe_source(table, row, True, 0, 0)["seed"] == 0
        assert describe_source(None, row, True, 0, 2)["context_key"] == "online-130-1-2"
        assert describe_source(None, row, False, 0, 2)["reason"] == "missing_source_table"
        for online in (True, False):
            with pytest.raises(ValueError):
                describe_source(table, row, online, 2, 1)
        wrong = dict(m, run_id="wrong")
        assert read_run_inputs(file, wrong) is None
        with pytest.raises(ValueError, match="does not match"):
            read_run_inputs(file, wrong, root)
        table["protocol"]["tasks"][0]["seeds"][2] += 1
        (root / "eval_inputs.json").write_text(json.dumps(table))
        assert read_run_inputs(file, m) is None
    entries = {
        "source": [0, -1],
        "agent": [0, -1],
        "seed": [9, -1],
        "online": [False, False],
        "valid": [True, False],
    }
    annotate_sources(entries, {"candidates": 1}, None, row, hits=True)
    assert entries["sources_detail"][0]["seed"] == 9 and entries["sources_detail"][1] is None
    with pytest.raises(ValueError, match="Negative"):
        annotate_sources(entries, {"candidates": 2, "online": False}, None, row, hits=False)


@pytest.mark.parametrize(
    "name,value",
    [
        ("damage_reward", 0.99),
        ("kill_reward", float("nan")),
        ("alive_hp_weight", float("inf")),
        ("dynamic_win_bonus", 1),
        ("quantization_bits", 20.0),
        ("initial_mask", False),
        ("kill_reward", True),
    ],
)
def test_conflicting_audit(name, value):
    from src.tabx_maicc.eval_tools.report import reward_mode
    from src.tabx_reward.spec import POSITIVE_ALIVE, resolve_spec

    record = {
        "tabx_reward": {"mode": POSITIVE_ALIVE},
        "reward_spec": resolve_spec(POSITIVE_ALIVE),
        "reward_audit": {"spec": {name: value}},
    }
    with pytest.raises(ValueError, match=rf"run.json: reward_audit.spec.{name}"):
        reward_mode(record, source="run.json")
    record["reward_audit"]["spec"] = None
    with pytest.raises(ValueError, match="must be an object"):
        reward_mode(record)


def test_training_revision_and_checkpoint(tmp_path):
    from src.tabx_maicc.eval_tools.inputs import read_eval_checkpoint, training_revision
    from src.tabx_reward.spec import POSITIVE_ALIVE

    state = {
        "config": {"episode_limit": 2, "tabx_reward_mode": POSITIVE_ALIVE, "min_return": 0, "max_return": 2},
        "stage": "dt",
        "semantics_version": 2,
        "tabx_reward": {"mode": POSITIVE_ALIVE},
        "reward": {"mode": "shared_team_0"},
        "action_labels": "behavior",
        "git_commit": "old",
    }
    ckpt = tmp_path / "dt/checkpoints/00126563.pt"
    run = tmp_path / "run.json"
    audit = {"maicc_commit": "15a2f58", "spec": {"damage_reward": 0.99}}
    assert training_revision({}, state)["training_commit"] == "old"
    assert training_revision({}, {})["training_commit"] is None
    info = training_revision({"reward_audit": audit}, state)
    assert info["training_commit"] == "15a2f58" and info["training_commit_conflict"]
    assert info["training_commit_source"] == "run.reward_audit.maicc_commit"
    read_eval_checkpoint(ckpt, lambda _: state)
    bad = dict(state, reward_audit=audit)
    with pytest.raises(ValueError, match="00126563.pt: reward_audit.spec.damage_reward"):
        read_eval_checkpoint(ckpt, lambda _: bad)
    run.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="run.json: reward_audit.spec.damage_reward"):
        read_eval_checkpoint(ckpt, lambda _: state)
