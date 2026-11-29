"""Shared pytest setup (issue #14). Puts the repo root and stress/ on sys.path and sends every
result file to a temporary directory, so running the tests never rewrites results/*.json."""
import os
import sys

# One BLAS/OpenMP thread per process: on a shared 4-core box the default thread pools
# oversubscribed and verify_b6 ran ~10x slower (8 s vs 90 s for N=10). Must be set before numpy
# loads: https://numpy.org/doc/stable/reference/global_state.html#number-of-threads-used-for-linear-algebra
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pytest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "stress")):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(autouse=True)
def _results_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGINT_RESULTS_DIR", str(tmp_path))
    return tmp_path
