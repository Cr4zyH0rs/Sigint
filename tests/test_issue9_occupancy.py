"""Issue #9: wide-mode occupancy must not report the receiver passband as a signal, short
inputs get no band, and the stored measurement matches the stored label."""
import numpy as np
import pytest
from scipy.signal import butter, lfilter

from sigint import features
from sigint import pipeline as pl
from sigint.db import Log

FS = 12000


def _noise(seed, filt=None):
    w = np.random.default_rng(seed).normal(0, 1, 180000)
    return w if filt is None else lfilter(*filt, w)


@pytest.mark.parametrize("label", ["olivia", "stanag4481", "pactor1", "fsq", "mt63", "psk8"])
def test_noise_through_300_2700_is_not_a_signal(label):
    f = butter(8, [300, 2700], "band", fs=FS)
    found_old = sum(features.occupancy_for(label, _noise(s, f), passband=False)[0] is not None for s in range(5))
    found_new = sum(features.occupancy_for(label, _noise(s, f))[0] is not None for s in range(5))
    assert found_old == 5          # the bug: every noise window had a 2 kHz "signal"
    assert found_new == 0


def test_wide_signal_on_noise_still_found():
    t = np.arange(180000) / FS
    rng = np.random.default_rng(1)
    sig = sum(np.cos(2 * np.pi * (1000 + 31.25 * k) * t + rng.uniform(0, 6)) for k in range(32))  # 1 kHz
    x = lfilter(*butter(8, [300, 2700], "band", fs=FS), sig / sig.std() * 3 + rng.normal(0, 1, len(t)))
    fc, bw, _ = features.occupancy_for("olivia", x)
    assert fc == pytest.approx(1484, abs=60) and 800 < bw < 1300


@pytest.mark.parametrize("n", [12000, 8160])     # 1 s and 0.68 s, as in the issue
def test_short_input_has_no_band(n):
    assert features.occupancy(np.random.default_rng(0).normal(0, 1, n))[0] is None


class _Clf:
    def featurize(self, x):
        return x

    def predict(self, spec):
        p = np.zeros(76)
        p[1] = 0.55       # "cw" at 0.55 -> unknown after the confidence gate
        return "cw", 0.55, p


def test_measurement_redone_for_final_label(tmp_path, monkeypatch):
    calls = []
    real = features.occupancy_for
    monkeypatch.setattr(features, "occupancy_for", lambda lab, x, **k: (calls.append(lab), real(lab, x, **k))[1])
    p = pl.Pipeline(_Clf(), Log(str(tmp_path / "o.sqlite")), None)
    r = p.process(_noise(3) * 0.1, 0.0)
    assert r.label == "unknown" and calls == ["cw", ""]
