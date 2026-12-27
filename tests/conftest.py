"""Shared CPU integration fixtures."""

import pytest


@pytest.fixture(scope="session")
def real_traces(tmp_path_factory):
    from test_tabx_eval_runtime import make_real_traces

    return make_real_traces(tmp_path_factory)
