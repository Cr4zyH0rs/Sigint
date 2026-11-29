"""Issue #6: an exception while processing one window must not stop live capture."""
import json
import logging
import sqlite3

import numpy as np

from sigint import pipeline as pl
from sigint.db import Log


class _Clf:
    def __init__(self, fail_at=()):
        self.n, self.fail_at = 0, set(fail_at)

    def featurize(self, x):
        self.n += 1
        if self.n in self.fail_at:
            raise IndexError("simulated ACF failure on short input")
        return x

    def predict(self, spec):
        p = np.zeros(76)
        p[1] = 1.0
        return "cw", 1.0, p


class _Cap:
    """Capture stub that always has the window."""
    fs = 12000

    def utc_to_index(self, t):
        return 0


def _pipe(tmp_path, clf):
    p = pl.Pipeline(clf, Log(str(tmp_path / "w.sqlite")), None)
    p._last = 0.0
    return p


def test_one_failing_window_does_not_stop_the_loop(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(pl.slicer, "slice_window_status",
                        lambda c, t: (np.full(180000, 0.1, np.float32), "ok"))
    p = _pipe(tmp_path, _Clf(fail_at={2}))
    with caplog.at_level(logging.ERROR, logger="sigint"):
        out = p.poll_once(_Cap(), 15 * 5 + 1)   # windows 15, 30, 45, 60 are due
    assert [r.utc_start for r in out] == [15.0, 45.0, 60.0]
    assert p.failures == {"IndexError": 1}
    rec = [r for r in caplog.records if r.getMessage().startswith("window_failed")]
    data = json.loads(rec[0].getMessage().split(" ", 1)[1])
    assert data["utc_start"] == 30.0 and data["error"] == "IndexError"
    assert "featurize" in data["where"]
    assert p._last == 60.0   # the failed window is not retried forever


def test_database_integrity_error_is_contained(tmp_path, monkeypatch):
    monkeypatch.setattr(pl.slicer, "slice_window_status",
                        lambda c, t: (np.full(180000, 0.1, np.float32), "ok"))
    p = _pipe(tmp_path, _Clf())
    real = p.db.log_window
    calls = {"n": 0}

    def flaky(utc_start, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:   # NaN utc_start -> NOT NULL constraint, as in the issue
            return real(float("nan"), *a, **k)
        return real(utc_start, *a, **k)
    p.db.log_window = flaky
    out = p.poll_once(_Cap(), 46)
    assert [r.utc_start for r in out] == [30.0]
    assert p.failures == {"IntegrityError": 1}
    assert issubclass(sqlite3.IntegrityError, Exception)
