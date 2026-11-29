"""Issue #11: --wav mode must slice files into 15 s windows, take the time from the file and
isolate failures per file and per window."""
import datetime as dt
import os

import numpy as np
import pytest
import soundfile as sf

from sigint import features
from sigint import pipeline as pl
from sigint.db import Log


class _Clf:
    def __init__(self, fail_on=None):
        self.fail_on, self.n = fail_on, 0

    def featurize(self, x):
        self.n += 1
        assert len(x) == features.N_WIN
        if self.n == self.fail_on:
            raise RuntimeError("boom")
        return x

    def predict(self, spec):
        p = np.zeros(76)
        p[1] = 1.0
        return "cw", 1.0, p


def _wav(path, seconds, fs=48000, seed=0):
    x = np.random.default_rng(seed).normal(0, 0.1, int(seconds * fs)).astype(np.float32)
    sf.write(path, x, fs)
    return path


@pytest.mark.parametrize("n", [179000, 120000, 240000])
def test_spectrogram_mc_rejects_other_lengths_clearly(n):
    with pytest.raises(ValueError, match="exactly 180000"):
        features.spectrogram_mc(np.zeros(n, np.float32))


def test_spectrogram_mc_shape():
    x = np.random.default_rng(0).normal(0, 0.1, features.N_WIN).astype(np.float32)
    assert features.spectrogram_mc(x).shape == features.MC_SHAPE


def test_wav_windows_cover_file_without_padding():
    x = np.arange(12000 * 40, dtype=np.float32)       # 40 s
    w = list(pl.wav_windows(x, 100.0))
    assert [t for t, _ in w] == [100.0, 115.0, 125.0]  # last window ends at the file end
    assert all(len(v) == 180000 for _, v in w)
    assert w[-1][1][-1] == x[-1]
    assert list(pl.wav_windows(x[:12000 * 10], 0.0)) == []


def test_start_time_sources(tmp_path):
    f = _wav(str(tmp_path / "261129_041500.wav"), 15)
    t, src = pl.wav_start_utc(f, 15.0)
    assert src == "name"
    assert t == dt.datetime(2026, 11, 29, 4, 15, tzinfo=dt.timezone.utc).timestamp()
    g = _wav(str(tmp_path / "rec.wav"), 15)
    os.utime(g, (1_000_015.0, 1_000_015.0))
    assert pl.wav_start_utc(g, 15.0) == (1_000_000.0, "mtime")
    assert pl.wav_start_utc(g, 15.0, 5.0) == (5.0, "arg")


def test_run_wavs_isolates_bad_file_and_bad_window(tmp_path):
    good = _wav(str(tmp_path / "261129_040000.wav"), 31)  # 3 windows: 0, 15, 16
    short = _wav(str(tmp_path / "short.wav"), 5)
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not audio")
    p = pl.Pipeline(_Clf(fail_on=2), Log(str(tmp_path / "w.sqlite")), None)
    bad = pl.run_wavs(p, [str(junk), short, good])
    assert bad == 3   # unreadable file, too-short file, one failed window
    rows = p.db._conn().execute("SELECT utc_start FROM windows ORDER BY id").fetchall()
    t0 = dt.datetime(2026, 11, 29, 4, 0, tzinfo=dt.timezone.utc).timestamp()
    assert [r[0] for r in rows] == [t0, t0 + 16.0]
