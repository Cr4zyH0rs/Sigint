"""Issue #4: silence and low-confidence windows must not be logged as a confident mode."""
import os

import numpy as np
import pytest

from sigint import pipeline as pl
from sigint.db import Log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "data", "resnet18_modes_b15_10.pt")


class _Clf:
    def __init__(self, conf):
        self.conf, self.calls = conf, 0

    def featurize(self, x):
        self.calls += 1
        return x

    def predict(self, spec):
        p = np.full(76, (1 - self.conf) / 75)
        p[1] = self.conf
        return "cw", self.conf, p


def _proc(tmp_path, clf, x, **kw):
    p = pl.Pipeline(clf, Log(str(tmp_path / "r.sqlite")), None, **kw)
    return p, p.process(x, 1_000_000.0)


@pytest.mark.parametrize("x", [np.zeros(180000, np.float32),
                               np.random.default_rng(0).normal(0, 1e-7, 180000).astype(np.float32)])
def test_silence_is_not_classified(tmp_path, x):
    clf = _Clf(1.0)
    p, r = _proc(tmp_path, clf, x)
    assert r.label == "silence" and clf.calls == 0
    row = p.db._conn().execute("SELECT label FROM windows").fetchone()
    assert row == ("silence",)
    assert p.rejected["silence"] == 1


def test_low_confidence_is_unknown_in_id_only_mode(tmp_path):
    x = np.random.default_rng(1).normal(0, 0.1, 180000).astype(np.float32)
    p, r = _proc(tmp_path, _Clf(0.55), x)
    assert not p.label_mode and r.label == "unknown" and r.confidence == pytest.approx(0.55)
    p, r = _proc(tmp_path, _Clf(0.95), x)
    assert r.label == "cw"


def test_thresholds_can_be_changed(tmp_path):
    x = np.random.default_rng(1).normal(0, 0.1, 180000).astype(np.float32)
    assert _proc(tmp_path, _Clf(0.55), x, min_conf=0.5)[1].label == "cw"
    assert _proc(tmp_path, _Clf(0.95), x, min_dbfs=0.0)[1].label == "silence"


def test_window_dbfs():
    assert pl.window_dbfs(np.zeros(10)) == float("-inf")
    assert pl.window_dbfs(np.ones(10)) == pytest.approx(0.0)
    assert pl.window_dbfs(np.full(10, 1 / 32768)) == pytest.approx(-90.3, abs=0.05)


@pytest.mark.skipif(not os.path.exists(MODEL), reason="shipped model not present")
def test_shipped_model_zeros_and_near_silence(tmp_path):
    pytest.importorskip("torch")
    from sigint.model import Classifier
    clf = Classifier(MODEL)
    for x in (np.zeros(180000, np.float32),
              np.random.default_rng(2).normal(0, 1e-7, 180000).astype(np.float32)):
        r = pl.Pipeline(clf, Log(str(tmp_path / "m.sqlite")), None).process(x, 0.0)
        assert r.label == "silence"
