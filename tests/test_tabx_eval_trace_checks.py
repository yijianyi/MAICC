"""Run consistency checks on private in-memory copies of the real CPU traces."""

import io
import json
import sys

import h5py
import numpy as np
import pytest

from src.tabx_maicc.eval_tools.replay import meta, step_view, verify
from src.tabx_maicc.eval_tools.trace_checks import (
    PRNGCompatibilityError,
    verify_query_rtg,
)


@pytest.fixture
def trace(real_traces, request):
    root, _, rows = real_traces
    path = root / rows[getattr(request, "param", 0)]["trace_path"]
    with h5py.File(io.BytesIO(path.read_bytes()), "r+") as h:
        assert verify(h)
        yield h


@pytest.mark.parametrize(
    ("trace", "path"),
    [
        (0, "frames/obs_model"),
        (0, "retrieval/query/rtg"),
        (0, "decisions/ally/masked_logits"),
        (0, "decisions/enemy/action"),
        (0, "rng/step_key"),
        (0, "retrieval/candidates/score"),
        (2, "retrieval/candidates/score"),
    ],
    indirect=["trace"],
)
def test_single_change(trace, path):
    h = trace
    live = h["decisions/active"][:]
    t, i = map(int, np.argwhere(live[:, :10])[0])
    index = (t, i)
    if path == "frames/obs_model":
        index += (0,)
    elif path == "decisions/ally/masked_logits":
        index += (int(np.flatnonzero(h["frames/avail_actions"][t, i])[0]),)
    elif path == "decisions/enemy/action":
        index = tuple(np.argwhere(live[:, 10:])[0])
    elif path == "rng/step_key":
        index = (0, 0)
    elif path == "retrieval/candidates/score":
        assert bool(h["retrieval/query/online"][index]) == (meta(h)["row"]["task_episode"] == 3)
        index += (0,)
    value = h[path][index]
    h[path][index] = (
        int(value) ^ 1
        if path == "rng/step_key"
        else (int(value) + 1) % 8
        if path.endswith("/action")
        else value + 0.25
    )
    with pytest.raises(ValueError, match=rf"task=130.*seed=.*{path}.*expected=.*actual="):
        verify(h)


def test_illegal_masked_logits(trace):
    valid = trace["decisions/active"][:, :10]
    legal = trace["frames/avail_actions"][:-1, :10]
    idx = tuple(np.argwhere(valid[..., None] & ~legal)[0])
    trace["decisions/ally/masked_logits"][idx] = 0
    with pytest.raises(ValueError, match="masked_logits"):
        verify(trace)


def replace_meta(h, m):
    del h["meta/json"]
    h["meta/json"] = json.dumps(m)


def test_legacy_and_missing_jax(trace, monkeypatch):
    m = meta(trace)
    del m["return_weight"]
    replace_meta(trace, m)
    with pytest.raises(ValueError, match="Missing meta/return_weight"):
        verify(trace)
    del m["diagnostics_version"]
    replace_meta(trace, m)
    monkeypatch.setitem(sys.modules, "jax", None)
    status = {}
    assert verify(trace, coverage=status)
    assert status["score_weights"] == "unavailable"
    assert status["rng_values"] == "skipped_no_jax"
    assert verify(trace, inputs={"config": {"return_weight": 1}}, coverage=status)
    assert status["score_weights"] == "checked"
    with pytest.raises(ModuleNotFoundError):
        verify(trace, check_keys="required")


def test_incompatible_prng(trace):
    m = meta(trace)
    m["threefry_partitionable"] = not m["threefry_partitionable"]
    replace_meta(trace, m)
    with pytest.raises(PRNGCompatibilityError):
        verify(trace)


def test_standalone_step(trace):
    for t in (0, 1):
        for i in (0, 9, 10):
            view = step_view(trace, t, i, True, inputs=None)
            np.testing.assert_array_equal(view["reward"], trace["transitions/reward"][t])
            np.testing.assert_array_equal(view["visible_mask"], trace["frames/visible"][t, i].reshape(20))
            np.testing.assert_array_equal(view["attackable_mask"], trace["frames/attackable"][t, i].reshape(20))
            if i == 0:
                assert view["hits"]["sources_detail"][0]["reason"] == "missing_source_table"
                assert view["hits"]["sources_detail"][1] is None


def test_rtg_uses_only_prior_rewards():
    valid = np.array([[True], [True], [False]])
    h = {
        "transitions/reward": np.array([[0.25, 0], [0.5, 1], [0, 0]]),
        "retrieval/query/rtg": np.array([[2], [1.75], [np.nan]]),
    }
    verify_query_rtg(h, {"max_return": 2}, valid)
    h["retrieval/query/rtg"][1] = 1.25
    with pytest.raises(ValueError, match="t=1 unit=0|t=1 step=2 unit=0"):
        verify_query_rtg(h, {"max_return": 2}, valid)


def test_empty_candidate_pool():
    from src.tabx_maicc.eval_tools.trace_checks import verify_candidate_blocks

    with h5py.File(io.BytesIO(), "w") as h:
        query = h.create_group("retrieval/query")
        valid = np.array([[True, False]])
        query["candidates"] = [[0, -1]]
        query["online"] = np.zeros_like(valid)
        query["padding"] = [[2, -1]]
        m = {"k": 2, "row": {}}
        assert not verify_candidate_blocks(h, m, valid, None)
        assert not verify_candidate_blocks(h, m, np.zeros_like(valid), None)
        query["padding"][0, 0] = 1
        with pytest.raises(ValueError, match="padding"):
            verify_candidate_blocks(h, m, valid, None)


def test_ties_have_no_prescribed_source_order():
    from src.tabx_maicc.eval_tools.trace_checks import verify_selection

    values = np.ones((1, 1, 3))
    c = dict.fromkeys(
        ("similarity", "team_return", "individual", "similarity_term", "team_term", "individual_term", "score"),
        values,
    )
    c.update(
        source=np.arange(3).reshape(values.shape),
        agent=np.zeros_like(values, int),
        selected=np.array([[[False, True, True]]]),
    )
    hits = {name: a[..., 2:0:-1] for name, a in c.items()}
    hits.update(valid=hits["selected"], online=hits["selected"])
    verify_selection(c, hits, values.astype(bool), np.array([[2]]), np.array([[True]]), 0)


def test_disabled_units_need_no_logits():
    from src.tabx_maicc.eval_tools.fields import ATTACK_COUNTS
    from src.tabx_maicc.eval_tools.trace_checks import verify_decisions

    active = np.zeros((1, 20), bool)
    actions = np.full(active.shape, 7)
    h = {
        "frames/units/status/is_alive": np.ones((2, 20), bool),
        "frames/units/status/is_disabled": np.ones((2, 20), bool),
        "frames/units/status/attack_type": np.zeros((2, 20), int),
        "frames/avail_actions": np.ones((2, 20, 8), bool),
        "frames/attackable": np.ones((2, 20, 20), bool),
        "decisions/enemy/decision_valid": active[:, 10:],
        "decisions/enemy/action": actions[:, 10:],
    }

    row = dict.fromkeys(ATTACK_COUNTS, 0)
    row.update(attackable=0, attack_metrics_version=2)
    verify_decisions(h, {"row": row}, active, actions)
