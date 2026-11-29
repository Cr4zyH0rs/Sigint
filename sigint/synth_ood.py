"""Inputs that belong to none of the classes ("outliers"), for the reject gate (issues #2, #4).

Outlier exposure (Hendrycks, Mazeika & Dietterich, "Deep Anomaly Detection with Outlier
Exposure", ICLR 2019, https://arxiv.org/abs/1812.04606) trains the classifier to give such
inputs a flat (uniform) output, so the max-probability gate in sigint/pipeline.py rejects them.

TRAIN_KINDS are used for training (stress/make_dataset.py N ood); HELD_OUT_KINDS are never
trained on and only measure how the gate generalises (stress/tune_reject.py). Every window gets
the same receiver filter and noise model as the classes (synth.receiver_filter, synth.add_awgn).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .synth import FS, N_WIN, add_awgn, receiver_filter

TRAIN_KINDS = ("carrier", "hum", "sweep", "am_noise")
HELD_OUT_KINDS = ("two_tone", "buzz")


def _t():
    return np.arange(N_WIN) / FS


def carrier(rng):
    """A steady unmodulated carrier (a birdie, an AM carrier with silent audio, a test tone)."""
    f0 = rng.uniform(300, 2900)
    return np.cos(2 * np.pi * f0 * _t() + rng.uniform(0, 2 * np.pi))


def hum(rng):
    """Mains hum and its harmonics (50 or 60 Hz ground loop into the sound card)."""
    f = rng.choice([50.0, 60.0])
    a = rng.uniform(0.2, 1.0, 12) / np.arange(1, 13) ** rng.uniform(0.3, 1.2)
    return sum(a[k] * np.sin(2 * np.pi * f * (k + 1) * _t() + rng.uniform(0, 6.3)) for k in range(12))


def sweep(rng):
    """Linear frequency sweep (tuning across the band, a swept test tone)."""
    f0, f1 = sorted(rng.uniform(200, 3000, 2))
    rate = (f1 - f0) / rng.uniform(1.0, 15.0)
    t = _t() % ((f1 - f0) / max(rate, 1e-6))
    return np.sin(2 * np.pi * (f0 * t + rate / 2 * t ** 2))


def am_noise(rng):
    """An AM carrier whose audio is noise-like (an AM broadcast heard off-tune on USB)."""
    mod = sosfiltfilt(butter(4, rng.uniform(150, 800), fs=FS, output="sos"), rng.normal(0, 1, N_WIN))
    return carrier(rng) * (1 + rng.uniform(0.2, 0.8) * mod / (mod.std() + 1e-12))


def two_tone(rng):
    """Steady two-tone test signal (held out)."""
    f0 = rng.uniform(500, 1500)
    return np.cos(2 * np.pi * f0 * _t()) + np.cos(2 * np.pi * (f0 + rng.uniform(300, 1500)) * _t())


def buzz(rng):
    """Square-wave buzz (switching-supply / digital interference, held out)."""
    f = rng.uniform(80, 700)
    return np.sign(np.sin(2 * np.pi * f * _t()))


KINDS = dict(carrier=carrier, hum=hum, sweep=sweep, am_noise=am_noise, two_tone=two_tone, buzz=buzz)


def generate(kind: str, rng: np.random.Generator, snr_db: float | None = None):
    """Outlier window like synth.generate: receiver noise at `snr_db` (2500 Hz reference),
    receiver filter, scaled to 0.1 RMS. snr_db None draws 0..30 dB."""
    x = KINDS[kind](rng)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12)
    snr = float(rng.uniform(0, 30)) if snr_db is None else snr_db
    x = add_awgn(x, snr, rng, 1.0)
    x, rx = receiver_filter(x, rng)
    x = x / (np.std(x) + 1e-12) * 0.1
    return x.astype(np.float32), dict(kind=kind, snr=snr, rx=rx)
