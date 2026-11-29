"""Batch 3 generators: windows cut from real fldigi transmissions.

Audio was produced by fldigi 4.2.03's own modulators (stress/record_fldigi.py):
fldigi transmits into a PulseAudio null sink and parecord captures it at 12 kHz.
Separate takes (different seeds and carrier frequencies) are used for training, validation
and testing. SIGINT_FLDIGI_SPLIT must be set to one of (issue #10, no default any more):
  train  takes in data/fldigi_tx/train/ minus the validation hold-out
  val    every VAL_EVERY-th take of each class in data/fldigi_tx/train/ (sorted by name), so
         validation windows never come from a take that training windows were cut from
  test   takes in data/fldigi_tx/test/
SIGINT_FLDIGI_HOLDOUT=0 restores the old behaviour (train = val = every train take), only to
rebuild the datasets behind models up to v0.13.x exactly.

Each window: random 15 s slice of a random take of that class (sub-modes rotate
across takes), random frequency shift, unit RMS, then AWGN at the requested SNR
(2500 Hz reference, same as the other generators).
"""
from __future__ import annotations

import glob
import os
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import hilbert, welch

from .synth import FS, N_WIN, add_awgn

NEW_CLASSES = ["olivia", "contestia", "mfsk", "thor", "dominoex", "mt63", "hell", "throb"]
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fldigi_tx")


SPLITS = ("train", "val", "test")
VAL_EVERY = 5


def split_files(split: str, cls: str) -> list[str]:
    """Take files of one class in one split (see module docstring)."""
    if split not in SPLITS:
        raise ValueError(f"SIGINT_FLDIGI_SPLIT must be one of {SPLITS}, got {split!r}")
    folder = "test" if split == "test" else "train"
    files = sorted(glob.glob(os.path.join(ROOT, folder, f"{cls}__*.wav")))
    if split == "test" or os.environ.get("SIGINT_FLDIGI_HOLDOUT", "1") == "0":
        return files
    val = files[VAL_EVERY - 1::VAL_EVERY] or files[-1:]   # at least one held-out take
    if len(files) < 2:
        raise FileNotFoundError(f"{cls}: need >= 2 train takes to hold one out, have {len(files)}")
    return val if split == "val" else [f for f in files if f not in val]


def check_splits(classes) -> dict:
    """Refuse empty or overlapping splits (by file name and by content hash). Returns counts."""
    import hashlib
    counts, seen = {}, {}
    holdout = os.environ.get("SIGINT_FLDIGI_HOLDOUT", "1") != "0"
    for cls in classes:
        for split in SPLITS:
            fs = split_files(split, cls)
            if not fs:
                raise FileNotFoundError(f"no fldigi takes for {cls} in split {split} ({ROOT})")
            counts[(cls, split)] = len(fs)
            for f in fs:
                with open(f, "rb") as fh:
                    h = hashlib.sha256(fh.read()).hexdigest()
                prev = seen.setdefault(h, (split, f))
                if prev[0] != split and (holdout or "test" in (prev[0], split)):
                    raise ValueError(f"{f} ({split}) has the same audio as {prev[1]} ({prev[0]})")
    return counts


@lru_cache(maxsize=None)
def _takes(split: str, cls: str):
    out = []
    for f in split_files(split, cls):
        x, fs = sf.read(f, dtype="float64")
        assert fs == FS, f
        on = np.flatnonzero(np.abs(x) > 0.01 * np.abs(x).max())
        x = x[on[0]:on[-1]] if len(on) else x  # trim silence before key-up / after abort
        sub = os.path.basename(f).split("__")[1]
        out.append((sub, x))
    if not out:
        raise FileNotFoundError(f"no fldigi takes for {cls} in {split} ({ROOT}); record them "
                                f"with stress/record_fldigi.py, they are not in the repository")
    return out


def _centroid_bw(x):
    f, p = welch(x, fs=FS, nperseg=4096)
    band = (f > 100) & (f < 3500)
    f, p = f[band], p[band]
    occ = f[p > 0.01 * p.max()]
    return float(np.sum(f * p) / np.sum(p)), float(occ.max() - occ.min())


def generate(cls: str, rng, snr_db: float):
    split = os.environ.get("SIGINT_FLDIGI_SPLIT")
    if not split:
        # the old default "test" made the README quick start train on the test takes (issue #10)
        raise RuntimeError("set SIGINT_FLDIGI_SPLIT to train, val or test")
    takes = _takes(split, cls)
    sub, x = takes[int(rng.integers(len(takes)))]
    if len(x) > N_WIN:
        s = int(rng.integers(0, len(x) - N_WIN))
        x = x[s:s + N_WIN]
    else:  # shorter take: place it at a random offset
        y = np.zeros(N_WIN)
        s = int(rng.integers(0, N_WIN - len(x) + 1))
        y[s:s + len(x)] = x
        x = y
    c0, bw = _centroid_bw(x)
    half = min(bw / 2 + 50, 1250)
    target = float(rng.uniform(max(300 + half, 700), min(2900 - half, 2300)) if 2900 - half > 300 + half else 1600)
    x = np.real(hilbert(x) * np.exp(2j * np.pi * (target - c0) * np.arange(N_WIN) / FS))
    on = np.abs(x) > 1e-3 * np.abs(x).max()
    x = x / np.sqrt(np.mean(x[on] ** 2))
    return add_awgn(x, snr_db, rng, 1.0), dict(submode=sub, centre=target)
