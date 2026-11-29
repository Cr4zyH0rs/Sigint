"""End-to-end pipeline: capture -> slice -> classify -> measure -> log -> explain.

Default mode is ID-only: each window is reported as mode label, confidence, UTC
time, audio-offset frequency and occupied bandwidth. No content decoder runs and
no message text is stored.

`--label-mode` (opt-in) additionally runs the content decoders (jt9, faster-whisper,
fldigi). It exists only to label amateur training data, e.g. keep an FT8 clip as
training data only if WSJT-X's own decoder confirms it is FT8.

Run live:   python -m sigint.pipeline --device "USB Audio CODEC" --model data/resnet18_modes.pt
Run on WAVs: python -m sigint.pipeline --wav file1.wav file2.wav ... [--wav-utc 2026-11-29T04:00:00Z]
             Each file is cut into 15 s windows (see wav_windows); the window time comes from
             --wav-utc, else a WSJT-X style YYMMDD_HHMMSS name, else the file's modification
             time minus its length.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from . import acf, bandplan, decoders, features, signature, slicer
from .synth import CLASSES
from .db import Log
from .explain import Explainer, build_prompt, build_prompt_id

log = logging.getLogger("sigint")

# Reject gates (issue #4), applied in ID-only mode as well as label mode.
# - Level: a 16-bit sample's quantisation step is 1/32768 of full scale = -90.3 dBFS, so a
#   window whose RMS is below -90 dBFS carries no receiver audio (muted rig, cable out, idle
#   codec, digital silence). Logged as "silence"; the classifier is not run.
# - Confidence: a top-class probability below 0.7 is logged as "unknown". Chosen on tuning-seed
#   windows (stress/tune_reject.py, results/reject_tune_b15.json, 76-class model, 50 per class):
#   at SNR >= -10 dB it rejects 29 of 50 wrong windows and 15 of 2,691 correct ones (0.6 %), and
#   raises correctness among kept windows from 98.18 % to 99.22 %.
MIN_DBFS = -90.0
# Issue #8, measured on the shipped 76-class model through the full live path
# (stress/production_check.py, results/production_check_b15.json, 3,800 windows, SNR -20..+15 dB):
# - ACF second opinion (sigint/acf.py): 0 windows fixed, 2 broken. Off by default; the code
#   stays for stress/run_all.py's acf_check.
# - band plan (sigint/bandplan.py): 1 fixed, 0 broken; legitimate off-plan signals lost 0 of 112.
#   Kept: it is a soft prior that only matters for FT8/JS8/WSPR/JT9/FST4 look-alikes.
# - confidence gate on the classifier's own probability, not on the probability a check rewrote:
#   3 more windows right at SNR >= -10 dB (95.90 % vs 95.72 %), wrong labels the same (40 vs 42).
USE_ACF = False
MIN_CONF = 0.7
SILENCE = "silence"
UNKNOWN = "unknown"


def window_dbfs(x: np.ndarray) -> float:
    """RMS level of a float window in dB relative to full scale (1.0); -inf for all zeros."""
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(r) if r > 0 else float("-inf")


@dataclass
class WindowResult:
    utc_start: float
    label: str
    confidence: float
    freq_hz: float | None = None
    bw_hz: float | None = None
    snr_db: float | None = None
    decodes: list = field(default_factory=list)
    explanation: str = ""
    timings: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    clf_label: str | None = None        # the classifier's own pick, before any check (issue #8)
    clf_confidence: float | None = None
    steps: list = field(default_factory=list)   # e.g. ["bandplan:ft8->js8"]


class Pipeline:
    def __init__(self, classifier, db: Log, explainer: Explainer | None = None,
                 whisper=None, fldigi=None, min_conf=MIN_CONF, always_try_ft8=True,
                 label_mode=False, dial_hz=None, min_dbfs=MIN_DBFS, cat=None, use_acf=USE_ACF):
        self.clf, self.db, self.explainer = classifier, db, explainer
        self.label_mode = label_mode  # False = ID-only (default)
        self.dial_hz = dial_hz
        self.cat = cat          # sigint.cat.Rigctld: dial and mode read per window (issue #8)
        self.use_acf = use_acf
        self.llm_pool = None  # set to a ThreadPoolExecutor in live mode
        self.whisper, self.fldigi = whisper, fldigi
        self.min_conf = min_conf
        self.min_dbfs = min_dbfs
        self.rejected = {SILENCE: 0, UNKNOWN: 0}  # windows turned away by the gates
        # FT8 decoding is cheap (~1-2 s) and the classifier can miss weak FT8
        # under another label, so by default jt9 runs on every window.
        self.always_try_ft8 = always_try_ft8
        self._last = None      # start time of the newest window handled by poll_once
        self.skipped = {}      # reason -> count of windows that could not be read
        self.failures = {}     # exception type -> count of windows whose processing failed

    def _classes(self, probs):
        """Class names in the model's own output order (issue #7); synth.CLASSES only for
        classifier stubs without a class list."""
        c = getattr(self.clf, "classes", None)
        return list(c) if c is not None and len(c) == len(probs) else CLASSES[:len(probs)]

    def _explain(self, wid, prompt, res):
        ok, text = self.explainer.explain(prompt)
        res.explanation = text
        self.db.log_explanation(wid, self.explainer.model, text, ok)

    def route(self, label, x12k, res: WindowResult):
        decs = []
        try:
            if label == "ft8" or self.always_try_ft8:
                t = time.perf_counter()
                decs += decoders.decode_ft8(x12k)
                res.timings["jt9"] = time.perf_counter() - t
            if label == "ssb" and self.whisper is not None:
                t = time.perf_counter()
                decs += self.whisper.decode(x12k)
                res.timings["whisper"] = time.perf_counter() - t
            if label in ("rtty", "psk31") and self.fldigi is not None:
                t = time.perf_counter()
                self.fldigi.tune(label)
                decs += decoders.decode_fldigi(self.fldigi, label)
                res.timings["fldigi"] = time.perf_counter() - t
        except Exception as e:  # one bad decoder must not kill the loop
            res.errors.append(f"{label}: {type(e).__name__}: {e}")
            log.exception("decoder failed")
        return decs

    def _silence(self, x12k, utc_start, dial, level) -> WindowResult:
        """Log a window below the level gate as "silence" without classifying it."""
        self.rejected[SILENCE] += 1
        res = WindowResult(utc_start, SILENCE, 0.0)
        res.timings["level_dbfs"] = level
        wid = self.db.log_window(utc_start, SILENCE, 0.0, [], (), None, None, None, dial)
        res.timings["total"] = 0.0
        log.debug("window %s silence (%.1f dBFS, id %s)", utc_start, level, wid)
        return res

    def process(self, x12k: np.ndarray, utc_start: float, dial_hz: float | None = None,
                rig_mode: str | None = None) -> WindowResult:
        from .cat import sideband
        t0 = time.perf_counter()
        dial = dial_hz if dial_hz is not None else self.dial_hz
        dial_source = "cat" if dial_hz is not None and rig_mode is not None else ("cli" if dial is not None else None)
        # --dial-hz alone assumes USB, as the setup guide uses USB-D; CAT gives the real mode
        side = sideband(rig_mode) if rig_mode is not None else 1
        level = window_dbfs(x12k)
        if level < self.min_dbfs:
            # nothing from the receiver: the classifier would still name a class with high
            # confidence (all zeros -> dstar 0.69, 1e-7 noise -> throb/fsq up to 1.00; issue #4)
            return self._silence(x12k, utc_start, dial, level)
        spec = self.clf.featurize(x12k)
        t1 = time.perf_counter()
        label, conf, probs = self.clf.predict(spec)
        t2 = time.perf_counter()
        res = WindowResult(utc_start, label, conf, clf_label=label, clf_confidence=conf)
        measured_for = label

        def step(name, new):
            if new != res.label:
                res.steps.append(f"{name}:{res.label}->{new}")
        if label != "noise":
            res.freq_hz, res.bw_hz, res.snr_db = features.occupancy_for(label, x12k)
        if dial is not None and res.freq_hz is not None:
            # RF tie-breaker: FT8 vs JS8, JT9 vs WSPR vs FST4 (see bandplan.py)
            label, conf, probs = bandplan.reweight(probs, self._classes(probs), dial, res.freq_hz, side)
            step("bandplan", label)
            res.label, res.confidence = label, conf
        if self.use_acf and label in acf.WIDE_MIL:
            # periodicity second opinion for look-alike military modems (sigint/acf.py)
            label, conf, probs, _ = acf.reweight(label, probs, self._classes(probs), x12k, res.freq_hz)
            step("acf", label)
            res.label, res.confidence = label, conf
        if label in signature.CHECKED:
            # WWV / DTMF / HamDRM / STANAG 4539 only when their published signature is present;
            # otherwise "unknown" (sigint/signature.py)
            label, conf, probs, _ = signature.reweight(label, probs, self._classes(probs), x12k)
            step("signature", label)
            res.label, res.confidence = label, conf
        if res.clf_confidence < self.min_conf and label != UNKNOWN:
            # closed-set softmax always names a class; below MIN_CONF say so (issue #4). The gate
            # reads the classifier's own confidence: a check that passed keeps its label (issue #8)
            step("confidence", UNKNOWN)
            label = UNKNOWN
            res.label = label
        if label == UNKNOWN:
            self.rejected[UNKNOWN] += 1
        if label != measured_for:
            # the stored centre/bandwidth must be measured for the label that is stored (issue #9):
            # the band-plan, ACF, signature and confidence steps can change it after occupancy ran.
            # "unknown" gets the default settings (running-median floor).
            res.freq_hz = res.bw_hz = res.snr_db = None
            if label != "noise":
                res.freq_hz, res.bw_hz, res.snr_db = features.occupancy_for(
                    label if label != UNKNOWN else "", x12k)
        t25 = time.perf_counter()
        res.timings.update(spectrogram=t1 - t0, classify=t2 - t1, occupancy=t25 - t2)
        if self.label_mode:
            res.decodes = self.route(label, x12k, res)
        t3 = time.perf_counter()
        wid = self.db.log_window(utc_start, label, conf, probs, res.decodes, res.freq_hz,
                                 res.bw_hz, res.snr_db, dial, res.clf_label, res.clf_confidence,
                                 res.steps, dial_source, rig_mode)
        res.timings["db"] = time.perf_counter() - t3
        if self.explainer is not None:
            iso = dt.datetime.fromtimestamp(utc_start, dt.timezone.utc).isoformat()
            prompt = (build_prompt(iso, label, conf, res.decodes) if self.label_mode else
                      build_prompt_id(iso, label, conf, res.freq_hz, res.bw_hz, res.snr_db))
            if self.llm_pool is not None:
                # live mode: never block the capture loop on the LLM (a down server with
                # timeout=60 s and 2 retries would otherwise stall it ~3 minutes)
                self.llm_pool.submit(self._explain, wid, prompt, res)
            else:
                t4 = time.perf_counter()
                self._explain(wid, prompt, res)
                res.timings["llm"] = time.perf_counter() - t4
        res.timings["total"] = time.perf_counter() - t0
        return res

    # A window is retried on later polls until this many seconds after its end, so a late
    # audio callback (block length + device latency) never drops it (issue #5).
    RETRY_S = 5.0

    def poll_once(self, capture, now: float) -> list:
        """Slice and process every window that is due at time `now`.

        `_last` only advances past a window once it was processed or definitely cannot be
        read: overwritten, before capture start, or still missing RETRY_S after its end.
        Returns the WindowResults produced in this call.
        """
        out = []
        for t in slicer.next_boundaries(self._last, now):
            x, why = slicer.slice_window_status(capture, t)
            if x is None:
                if why in ("pending", "no_audio") and now < t + slicer.PERIOD + self.RETRY_S:
                    break  # not fully captured yet: try again on the next poll
                self.skipped[why] = self.skipped.get(why, 0) + 1
                log.warning("window %s skipped: %s", t, _SKIP_TEXT.get(why, why))
                self._last = t
                continue
            self._last = t
            try:
                if self.cat is not None:   # live dial and mode per window (issue #8)
                    dial, mode = self.cat.read()
                    r = self.process(x, t, dial, mode) if dial is not None else self.process(x, t)
                else:
                    r = self.process(x, t)
            except Exception as e:  # one bad window must not stop capture (issue #6)
                self._window_failed(t, e)
                continue
            log.info("%s %s conf=%.2f f=%s bw=%s", t, r.label, r.confidence,
                     r.freq_hz, r.bw_hz)
            out.append(r)
        return out

    def _window_failed(self, t, e: BaseException):
        """Log a failed window as one JSON object and count it; the loop carries on.

        Only per-window work (features, classifier, occupancy, checks, database, prompt,
        executor submit) is caught here. Configuration and model-load errors happen in
        main() before the loop starts and still end the program.
        """
        tb = traceback.extract_tb(e.__traceback__)
        where = f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} {tb[-1].name}" if tb else ""
        self.failures[type(e).__name__] = self.failures.get(type(e).__name__, 0) + 1
        log.error("window_failed %s", json.dumps({
            "utc_start": t, "error": type(e).__name__, "message": str(e)[:500],
            "where": where, "failures_total": sum(self.failures.values())}))
        log.debug("window %s traceback", t, exc_info=e)

    def run_live(self, capture, poll=0.5):
        from concurrent.futures import ThreadPoolExecutor
        self.llm_pool = ThreadPoolExecutor(max_workers=1)
        capture.start()
        # first candidate = the window in progress at start-up; it began before capture, so
        # it is skipped once as "before_start" instead of being zero-padded (issue #5)
        self._last = slicer.period_start(time.time()) - slicer.PERIOD
        try:
            while True:
                self.poll_once(capture, time.time())
                time.sleep(poll)
        finally:
            capture.stop()
            self.llm_pool.shutdown(wait=False, cancel_futures=True)


_SKIP_TEXT = {
    "before_start": "began before capture started",
    "overwritten": "already overwritten in the ring buffer (processing fell behind)",
    "pending": f"audio still missing {Pipeline.RETRY_S:.0f} s after the window end "
               "(input overflow or a stalled device)",
    "no_audio": "no audio callback yet",
    "invalid": "window longer than the ring buffer",
}


_WSJTX_NAME = re.compile(r"(\d{6})_(\d{6})")


def wav_start_utc(path: str, duration_s: float, given: float | None = None) -> tuple[float, str]:
    """UTC start of a recording and where it came from ("arg", "name" or "mtime").

    WSJT-X saves its .wav files as YYMMDD_HHMMSS.wav, named after the UTC start of the
    period (Qt date format "yyMMdd_hhmmss" in WSJT-X's widgets/mainwindow.cpp; the string is
    present in the Debian wsjtx 2.7.0 binary).
    Without a name like that, the file's modification time is taken as the end of the
    recording, which holds for a recorder that writes until it stops.
    """
    if given is not None:
        return float(given), "arg"
    m = _WSJTX_NAME.search(os.path.basename(path))
    if m:
        try:
            t = dt.datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")
            return t.replace(tzinfo=dt.timezone.utc).timestamp(), "name"
        except ValueError:
            pass
    return os.path.getmtime(path) - duration_s, "mtime"


def wav_windows(x12k: np.ndarray, t0: float, period: float = slicer.PERIOD):
    """Yield (utc_start, window) for consecutive 15 s windows of a 12 kHz recording.

    A remainder shorter than a window is covered by one more window aligned to the end of the
    file (it overlaps the previous one), so no audio is dropped and nothing is zero-padded.
    A file shorter than one window yields nothing.
    """
    n = int(round(period * slicer.OUT_FS))
    if len(x12k) < n:
        return
    k = 0
    for k in range(len(x12k) // n):
        yield t0 + k * period, x12k[k * n:(k + 1) * n]
    if len(x12k) % n:
        yield t0 + (len(x12k) - n) / slicer.OUT_FS, x12k[-n:]


def run_wavs(p: "Pipeline", files, utc=None, label_mode=False) -> int:
    """Process WAV files window by window. A bad file or window is reported and skipped.
    Returns the number of failures (files that could not be read plus failed windows)."""
    bad = 0
    for f in files:
        try:
            x, fs = sf.read(f, dtype="float32", always_2d=True)
            x = slicer.to_12k(x.mean(1), fs)
            t0, src = wav_start_utc(f, len(x) / slicer.OUT_FS, utc)
        except Exception as e:
            bad += 1
            log.error("wav_failed %s", json.dumps({"file": f, "error": type(e).__name__,
                                                   "message": str(e)[:500]}))
            continue
        wins = list(wav_windows(x, t0))
        if not wins:
            bad += 1
            log.error("wav_failed %s", json.dumps({"file": f, "error": "TooShort",
                                                   "message": f"{len(x) / slicer.OUT_FS:.1f} s < 15 s"}))
            continue
        for t, w in wins:
            try:
                r = p.process(w, t)
            except Exception as e:
                bad += 1
                p._window_failed(t, e)
                continue
            iso = dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f, iso, f"(time from {src})", r.label, f"{r.confidence:.2f}", r.freq_hz, r.bw_hz,
                  [d.text for d in r.decodes] if label_mode else "", r.explanation)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default="sigint.sqlite")
    ap.add_argument("--device")
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--wav", nargs="*")
    ap.add_argument("--wav-utc", help="UTC start of the --wav recordings, ISO 8601 "
                    "(e.g. 2026-11-29T04:00:00Z); default: from the file name or mtime")
    ap.add_argument("--ollama-model", default="llama3.2:3b")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--label-mode", action="store_true",
                    help="opt-in: also run content decoders to label training data")
    ap.add_argument("--dial-hz", type=float, help="fixed rig dial frequency (USB assumed), stored "
                    "with each window; --rigctld reads it live instead")
    ap.add_argument("--rigctld", metavar="HOST:PORT",
                    help="read dial frequency and mode per window from Hamlib rigctld (sigint/cat.py)")
    ap.add_argument("--min-conf", type=float, default=MIN_CONF,
                    help=f"below this top-class probability log 'unknown' (default {MIN_CONF})")
    ap.add_argument("--min-dbfs", type=float, default=MIN_DBFS,
                    help=f"below this window level log 'silence' (default {MIN_DBFS} dBFS)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    from .model import Classifier
    from .fldigi_client import FldigiClient
    cat = None
    if a.rigctld:
        from .cat import Rigctld
        host, _, port = a.rigctld.rpartition(":")
        cat = Rigctld(host or "localhost", int(port or 4532))
    whisper = fl = None
    if a.label_mode:
        fl = FldigiClient()
        fl = fl if fl.ping() else None
        try:
            whisper = decoders.WhisperDecoder(a.whisper)
        except Exception as e:
            log.warning("whisper unavailable: %s", e)
    p = Pipeline(Classifier(a.model), Log(a.db),
                 None if a.no_llm else Explainer(a.ollama_model), whisper, fl,
                 label_mode=a.label_mode, dial_hz=a.dial_hz, min_conf=a.min_conf,
                 min_dbfs=a.min_dbfs, cat=cat)
    if a.wav:
        utc = (dt.datetime.fromisoformat(a.wav_utc.replace("Z", "+00:00")).timestamp()
               if a.wav_utc else None)
        raise SystemExit(1 if run_wavs(p, a.wav, utc, a.label_mode) else 0)
    else:
        from .capture import AudioCapture
        p.run_live(AudioCapture(device=a.device, samplerate=a.samplerate))


if __name__ == "__main__":
    main()
