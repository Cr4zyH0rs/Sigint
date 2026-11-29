"""Shared pass/fail bookkeeping and audio measurements for the stress/verify_b*.py scripts.

GitHub issue #14 (https://github.com/Cr4zyH0rs/Sigint/issues/14): the verify scripts printed
numbers but never failed. Each script now records every comparison with `Checks`, writes the
list into its JSON under "checks" plus a top-level "all_ok", and `Checks.finish()` exits with
status 1 if any check failed (Python `sys.exit`: https://docs.python.org/3/library/sys.html#sys.exit ),
so a shell, `make` or CI step sees the failure.

Output directory: `results/` under the repository (as before), or `$SIGINT_RESULTS_DIR` if set,
so the test suite can write to a temporary directory instead of the tracked results.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.signal import hilbert

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def results_dir():
    d = os.environ.get("SIGINT_RESULTS_DIR") or os.path.join(ROOT, "results")
    os.makedirs(d, exist_ok=True)
    return d


def _num(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_num(u) for u in v]
    return float(v)


class Checks:
    """Collects named comparisons. Every method returns the pass/fail bool so callers can
    keep their old per-row "*_ok" fields."""

    def __init__(self):
        self.rows = []

    def _add(self, name, ok, **kw):
        ok = bool(ok)
        self.rows.append(dict(name=name, ok=ok, **kw))
        return ok

    def near(self, name, measured, expected, tol, ref=""):
        """|measured - expected| <= tol. `measured` None counts as a failure."""
        ok = measured is not None and np.isfinite(measured) and abs(measured - expected) <= tol
        return self._add(name, ok, measured=_num(measured), expected=_num(expected), tol=_num(tol), ref=ref)

    def between(self, name, measured, lo, hi, ref=""):
        ok = measured is not None and np.isfinite(measured) and lo <= measured <= hi
        return self._add(name, ok, measured=_num(measured), expected=[lo, hi], ref=ref)

    def all_near(self, name, measured, expected, tol, ref=""):
        """Element-wise; lengths must match."""
        m = list(measured)
        e = list(expected)
        ok = len(m) == len(e) and all(abs(a - b) <= tol for a, b in zip(m, e))
        return self._add(name, ok, measured=_num(m), expected=_num(e), tol=_num(tol), ref=ref)

    def true(self, name, cond, measured=None, expected=None, ref=""):
        return self._add(name, cond, measured=measured, expected=expected, ref=ref)

    @property
    def ok(self):
        return all(r["ok"] for r in self.rows)

    def failed(self):
        return [r for r in self.rows if not r["ok"]]

    def finish(self, out, filename, print_limit=None, exit=True):
        """Write `out` (+ checks, all_ok) to results_dir()/filename, print it, and exit 1 on any
        failed check. With exit=False the bool is returned instead (used by the tests)."""
        out = dict(out)
        out["checks"] = self.rows
        out["all_ok"] = self.ok
        path = os.path.join(results_dir(), filename)
        with open(path, "w") as f:
            json.dump(out, f, indent=1, default=float)
        txt = json.dumps(out, indent=1, default=float)
        print(txt if print_limit is None else txt[:print_limit])
        bad = self.failed()
        print(f"{len(self.rows) - len(bad)}/{len(self.rows)} checks passed -> {path}", file=sys.stderr)
        for r in bad:
            print(f"FAIL {r['name']}: measured {r.get('measured')} expected {r.get('expected')}"
                  f" tol {r.get('tol')} ({r.get('ref')})", file=sys.stderr)
        if exit:
            sys.exit(1 if bad else 0)
        return not bad


# ------------------------------------------------------------------ measurements from audio
def inst_freq(x, fs):
    """Instantaneous frequency (Hz) from the analytic signal (scipy.signal.hilbert:
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.hilbert.html )."""
    return np.diff(np.unwrap(np.angle(hilbert(x)))) * fs / (2 * np.pi)


def tone_runs(x, fs, min_step_hz, smooth_ms=2.0, min_run_ms=5.0):
    """Split a clean, phase-continuous FSK/MFSK waveform into steady-tone runs.

    The instantaneous frequency is box-smoothed over `smooth_ms`; a sample is a transition when
    the smoothed track moves by more than half the smallest tone step over one smoothing length.
    Returns (tones_hz, run_s): the median frequency of each steady run, and the time between
    the centres of consecutive transitions (one symbol, or several when a tone repeats).
    Nothing here reads the generator's tone list; it is measured from the audio only."""
    fi = inst_freq(np.asarray(x, float), fs)
    n = max(2, int(round(smooth_ms * fs / 1000)))
    s = np.convolve(fi, np.ones(n) / n, mode="same")
    d = np.zeros(len(s), bool)
    d[n:] = np.abs(s[n:] - s[:-n]) > min_step_hz / 2
    steady = ~d
    e = np.flatnonzero(np.diff(np.r_[0, steady.astype(int), 0]))
    starts, ends = e[::2], e[1::2]
    keep = (ends - starts) >= min_run_ms * fs / 1000
    starts, ends = starts[keep], ends[keep]
    tones = [float(np.median(fi[a + n: max(a + n + 1, b - n)])) for a, b in zip(starts, ends)]
    # transition centres: midpoint between the end of one run and the start of the next
    cen = (ends[:-1] + starts[1:]) / 2.0
    run_s = np.diff(cen) / fs
    return np.array(tones), run_s


def cluster(values, tol):
    """Sorted cluster centres of 1-D values, joining neighbours closer than `tol`."""
    v = np.sort(np.asarray(values, float))
    if not len(v):
        return []
    groups = [[v[0]]]
    for a in v[1:]:
        if a - groups[-1][-1] <= tol:
            groups[-1].append(a)
        else:
            groups.append([a])
    return [float(np.median(g)) for g in groups]


def symbol_s(run_s, lo_s, hi_s):
    """Shortest common run = one symbol: median of the runs inside [lo_s, hi_s]."""
    r = np.asarray(run_s)
    r = r[(r >= lo_s) & (r <= hi_s)]
    return float(np.median(r)) if len(r) else None
