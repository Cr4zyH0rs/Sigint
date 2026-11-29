"""Issue #5: the live loop must not drop windows that arrive late, and must never classify
a window that began before capture started (zero-padded ring)."""
import numpy as np
import pytest

from sigint import capture as cap_mod
from sigint import pipeline as pl
from sigint.capture import AudioCapture, RingBuffer

FS = 48000
BLOCK = 4800  # 0.1 s, the AudioCapture default


def test_read_abs_rejects_negative_start_and_n():
    r = RingBuffer(1000)
    r.write(np.ones(300, np.float32))
    assert r.read_abs(-100, 200) is None          # before the first sample
    assert r.status(-100, 200) == "before_start"
    assert r.read_abs(0, -1) is None
    assert r.status(0, -1) == "invalid"
    assert r.status(100, 300) == "pending"
    assert np.all(r.read_abs(0, 300) == 1)
    r.write(np.ones(1000, np.float32))
    assert r.status(0, 10) == "overwritten"


class _TimeInfo:
    def __init__(self, adc, cur):
        self.inputBufferAdcTime, self.currentTime = adc, cur


def test_anchor_uses_adc_time_when_given():
    c = AudioCapture(samplerate=FS, clock=lambda: 1000.0, latency=0.05)
    c._callback(np.zeros((BLOCK, 1), np.float32), BLOCK, _TimeInfo(9.85, 10.0), None)
    assert c.anchor == (0, pytest.approx(1000.0 - 0.15))
    # host API without timestamps: block length + reported latency
    c._callback(np.zeros((BLOCK, 1), np.float32), BLOCK, _TimeInfo(0.0, 0.0), None)
    assert c.anchor == (BLOCK, pytest.approx(1000.0 - 0.1 - 0.05))


class _FakeClf:
    def featurize(self, x):
        return x

    def predict(self, spec):
        p = np.zeros(76)
        p[1] = 1.0
        return "cw", 1.0, p


class _FakeDB:
    def __init__(self):
        self.rows = []

    def log_window(self, utc_start, *a, **k):
        self.rows.append(utc_start)
        return len(self.rows)


def _simulate(phase_s, minutes=10, start=1_000_003.3, poll=0.5):
    """Callbacks every 0.1 s, the first `phase_s` after a 0.1 s grid point; the consumer polls
    every `poll` s. Returns (processed window starts, pipeline)."""
    clock = {"t": start}
    c = AudioCapture(samplerate=FS, clock=lambda: clock["t"])
    db = _FakeDB()
    p = pl.Pipeline(_FakeClf(), db, None)
    p._last = pl.slicer.period_start(start) - 15  # as run_live does
    p.process = lambda x, t, dial_hz=None: (db.rows.append(t), pl.WindowResult(t, "cw", 1.0))[1]
    block_t = start - (start % 0.1) + 0.1  # end of first block on the 0.1 s grid
    next_poll = start
    end = start + minutes * 60
    while clock["t"] < end:
        cb = block_t + phase_s
        if cb <= next_poll:
            clock["t"] = cb
            c._callback(np.zeros((BLOCK, 1), np.float32), BLOCK, None, None)
            block_t += 0.1
        else:
            clock["t"] = next_poll
            p.poll_once(c, next_poll)
            next_poll += poll
    return db.rows, p


@pytest.mark.parametrize("phase", [0.0, 0.01, 0.03, 0.06, 0.099])
def test_no_window_dropped_for_late_callbacks(phase):
    rows, p = _simulate(phase)
    starts = np.array(rows)
    # every 15 s boundary after the capture start is processed exactly once, in order
    first = np.ceil(1_000_003.3 / 15) * 15
    assert starts[0] == first
    assert np.all(np.diff(starts) == 15)
    assert len(starts) >= 38           # 10 minutes = 40 windows minus the last partial ones
    assert p.skipped == {"before_start": 1}   # only the window that began before capture


def test_window_before_capture_start_is_never_classified():
    rows, p = _simulate(0.03, minutes=1)
    assert all(t >= 1_000_003.3 for t in rows)
