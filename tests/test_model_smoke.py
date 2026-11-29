"""Smoke test of the tracked model (issue #14): it loads, is deterministic, and labels clean
10 dB windows of a few basic modes correctly. Skipped when torch is not installed."""
import os
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "data", "resnet18_modes_b15_10.pt")   # docs/MODEL_CARD.md


@pytest.fixture(scope="module")
def clf():
    if not os.path.exists(MODEL):
        pytest.skip("tracked model not present")
    from sigint.model import Classifier
    return Classifier(MODEL)


def test_loads_and_is_deterministic(clf):
    from sigint import synth
    assert clf.model.fc.out_features <= len(synth.CLASSES)
    x, _ = synth.generate("cw", np.random.default_rng(0), 10.0)
    s = clf.featurize(x)
    labels = {clf.predict(s)[0] for _ in range(5)}
    assert len(labels) == 1


@pytest.mark.parametrize("mode", ["cw", "rtty", "psk31", "noise", "ft8"])
def test_clean_windows(clf, mode):
    if mode == "ft8" and not shutil.which("ft8sim"):
        pytest.skip("ft8sim (wsjtx) not installed")
    from sigint import synth
    rng = np.random.default_rng(14)
    hits = 0
    for _ in range(3):
        x, _ = synth.generate(mode, rng, 10.0)
        hits += clf.predict(clf.featurize(x))[0] == mode
    assert hits >= 2, f"{mode}: {hits}/3 correct at 10 dB"
