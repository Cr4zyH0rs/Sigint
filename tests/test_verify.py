"""Verify scripts (issue #14): their checks pass on the generators, and a wrong waveform makes
them fail. Scripts that need an external tool are skipped when it is missing."""
import shutil

import numpy as np
import pytest

from sigint.synth import FS
from verify_common import Checks, cluster, symbol_s, tone_runs


def test_checks_bookkeeping(tmp_path):
    c = Checks()
    assert c.near("a", 1.0, 1.05, 0.1)
    assert not c.near("b", 1.0, 2.0, 0.1)
    assert not c.near("none", None, 1.0, 0.1)
    assert c.between("c", 5, 0, 10)
    assert not c.all_near("d", [1, 2], [1, 2, 3], 0.1)      # length mismatch fails
    assert not c.finish({}, "x.json", exit=False)
    c2 = Checks()
    c2.true("bad", False)
    with pytest.raises(SystemExit) as e:
        c2.finish({}, "y.json")
    assert e.value.code == 1


def test_tone_runs_measures_audio():
    from sigint.synth_b9 import tone_seq
    f = [500.0, 600.0, 700.0, 600.0, 500.0] * 10
    x = tone_seq(f, [0.05] * len(f))
    tones, runs = tone_runs(x, FS, 100)
    assert cluster(tones, 5) == pytest.approx([500, 600, 700], abs=0.5)
    assert symbol_s(runs, 0.03, 0.08) == pytest.approx(0.05, abs=0.0005)


def test_verify_b6_passes():
    import verify_b6
    assert verify_b6.main(10, 6, exit=False)


def test_verify_b9_passes():
    if not shutil.which("espeak-ng"):
        pytest.skip("espeak-ng not installed (WWV voice)")
    import verify_b9
    assert verify_b9.main(exit=False)


def test_verify_b9_catches_wrong_xpa_tones(monkeypatch):
    """Shift every XPA tone by 7 Hz: the measured tone set no longer matches priyom's table."""
    if not shutil.which("espeak-ng"):
        pytest.skip("espeak-ng not installed (WWV voice)")
    import verify_b9
    from sigint import synth_b9
    orig = synth_b9._xpa_freqs
    monkeypatch.setattr(synth_b9, "_xpa_freqs", lambda rng: ([v + 7 for v in orig(rng)[0]], orig(rng)[1]))
    assert not verify_b9.main(exit=False)


def test_verify_b6_catches_wrong_packet_shift(monkeypatch):
    import verify_b6
    from sigint import synth_b6
    orig = synth_b6.fsk
    monkeypatch.setattr(synth_b6, "fsk", lambda bits, baud, f0, f1: orig(bits, baud, f0, f1 + 60))
    assert not verify_b6.main(5, 6, exit=False)


def test_verify_b7_passes():
    if not shutil.which("msk144sim"):
        pytest.skip("msk144sim (wsjtx) not installed")
    import verify_b7
    assert verify_b7.main(7, exit=False)


def test_verify_b8_passes():
    import os
    from sigint import synth_b8
    if not os.path.exists(synth_b8._TX):
        pytest.skip("tools/freedv_tx_min not built (gcc ... -lcodec2)")
    import verify_b8
    assert verify_b8.main(exit=False)


@pytest.mark.slow
def test_verify_b4_passes():
    import verify_b4
    assert verify_b4.main(10, 4, fldigi_takes=False, exit=False)


@pytest.mark.slow
def test_verify_b5_passes():
    import verify_b5
    assert verify_b5.main(3, 5, exit=False)
