"""End-to-end pipeline: capture -> slice -> classify -> measure -> log -> explain.

Default mode is ID-only: each window is reported as mode label, confidence, UTC
time, audio-offset frequency and occupied bandwidth. No content decoder runs and
no message text is stored.

`--label-mode` (opt-in) additionally runs the content decoders (jt9, faster-whisper,
fldigi). It exists only to label amateur training data, e.g. keep an FT8 clip as
training data only if WSJT-X's own decoder confirms it is FT8.

Run live:   python -m sigint.pipeline --device "USB Audio CODEC" --model data/resnet18_modes.pt
Run on WAVs: python -m sigint.pipeline --wav file1.wav file2.wav ...
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from . import acf, bandplan, decoders, features, signature, slicer
from .synth import CLASSES
from .db import Log
from .explain import Explainer, build_prompt, build_prompt_id
from .jobs import JobQueue

log = logging.getLogger("sigint")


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


class Pipeline:
    def __init__(self, classifier, db: Log, explainer: Explainer | None = None,
                 whisper=None, fldigi=None, min_conf=0.5, always_try_ft8=True,
                 label_mode=False, dial_hz=None, fldigi_sink="radio"):
        self.clf, self.db, self.explainer = classifier, db, explainer
        self.label_mode = label_mode  # False = ID-only (default)
        self.dial_hz = dial_hz
        # Live mode only (issue #13): bounded queues, oldest/stale jobs dropped (sigint/jobs.py).
        self.llm_pool = None      # JobQueue for LLM explanations
        self.fldigi_jobs = None   # JobQueue for label-mode fldigi playback (15 s per window)
        self.whisper, self.fldigi = whisper, fldigi
        self.fldigi_sink = fldigi_sink  # PulseAudio sink whose monitor fldigi captures from
        self.min_conf = min_conf
        # FT8 decoding is cheap (~1-2 s) and the classifier can miss weak FT8
        # under another label, so by default jt9 runs on every window.
        self.always_try_ft8 = always_try_ft8
        self._last = None      # start time of the newest window handled by poll_once
        self.skipped = {}      # reason -> count of windows that could not be read
        self.failures = {}     # exception type -> count of windows whose processing failed

    def _explain(self, wid, prompt, res):
        try:
            ok, text = self.explainer.explain(prompt)
        except Exception as e:  # explain() should not raise; never lose the row if it does
            log.exception("explainer raised")
            ok, text = False, f"LLM unavailable ({type(e).__name__})"
        res.explanation = text
        self.db.log_explanation(wid, self.explainer.model, text, ok)

    def _skip_explain(self, wid, res, reason):
        """A dropped LLM job still gets an explanation row saying why (issue #13)."""
        res.explanation = f"LLM skipped ({reason})"
        try:
            self.db.log_explanation(wid, self.explainer.model, res.explanation, False)
        except Exception:
            log.exception("could not log skipped explanation")

    def _prompt(self, label, conf, res):
        iso = dt.datetime.fromtimestamp(res.utc_start, dt.timezone.utc).isoformat()
        return (build_prompt(iso, label, conf, res.decodes) if self.label_mode else
                build_prompt_id(iso, label, conf, res.freq_hz, res.bw_hz, res.snr_db))

    def _submit_explain(self, wid, label, conf, res):
        prompt = self._prompt(label, conf, res)
        if self.llm_pool is not None:
            # live mode: never block the capture loop on the LLM. The queue is bounded and
            # drops oldest / stale jobs, and explain() has a total deadline (issue #13).
            self.llm_pool.submit(self._explain, wid, prompt, res,
                                 on_drop=lambda why: self._skip_explain(wid, res, why))
        else:
            t4 = time.perf_counter()
            self._explain(wid, prompt, res)
            res.timings["llm"] = time.perf_counter() - t4

    def _fldigi_decode(self, label, x12k, res):
        t = time.perf_counter()
        decs = decoders.decode_fldigi(self.fldigi, label, x12k, sink=self.fldigi_sink)
        res.timings["fldigi"] = time.perf_counter() - t
        return decs

    def _fldigi_job(self, wid, label, conf, x12k, res):
        """Live label mode: play the window into fldigi off the capture loop, then store its
        decodes and only then ask for the explanation, so the prompt includes them."""
        try:
            decs = self._fldigi_decode(label, x12k, res)
            res.decodes += decs
            self.db.add_decodes(wid, decs)
        except Exception as e:
            res.errors.append(f"{label}: {type(e).__name__}: {e}")
            log.exception("fldigi decoder failed")
        if self.explainer is not None:
            self._submit_explain(wid, label, conf, res)

    def _fldigi_dropped(self, wid, label, conf, res, why):
        res.errors.append(f"{label}: fldigi skipped ({why})")
        if self.explainer is not None:
            self._submit_explain(wid, label, conf, res)

    def route(self, label, x12k, res: WindowResult):
        """Run the label-mode decoders. Returns (decodes, fldigi_deferred)."""
        decs = []
        deferred = False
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
                if self.fldigi_jobs is not None:
                    deferred = True   # live: playback takes 15 s, done in _fldigi_job
                else:
                    decs += self._fldigi_decode(label, x12k, res)
        except Exception as e:  # one bad decoder must not kill the loop
            res.errors.append(f"{label}: {type(e).__name__}: {e}")
            log.exception("decoder failed")
        return decs, deferred

    def process(self, x12k: np.ndarray, utc_start: float, dial_hz: float | None = None) -> WindowResult:
        t0 = time.perf_counter()
        spec = self.clf.featurize(x12k)
        t1 = time.perf_counter()
        label, conf, probs = self.clf.predict(spec)
        t2 = time.perf_counter()
        dial = dial_hz if dial_hz is not None else self.dial_hz
        res = WindowResult(utc_start, label, conf)
        if label != "noise":
            res.freq_hz, res.bw_hz, res.snr_db = features.occupancy_for(label, x12k)
        if dial is not None and res.freq_hz is not None:
            # RF tie-breaker: FT8 vs JS8, JT9 vs WSPR vs FST4 (see bandplan.py)
            label, conf, probs = bandplan.reweight(probs, CLASSES[:len(probs)], dial, res.freq_hz)
            res.label, res.confidence = label, conf
        if label in acf.WIDE_MIL:
            # periodicity second opinion for look-alike military modems (sigint/acf.py)
            label, conf, probs, _ = acf.reweight(label, probs, CLASSES[:len(probs)], x12k, res.freq_hz)
            res.label, res.confidence = label, conf
        if label in signature.CHECKED:
            # WWV / DTMF / HamDRM / STANAG 4539 only when their published signature is present;
            # otherwise "unknown" (sigint/signature.py)
            label, conf, probs, _ = signature.reweight(label, probs, CLASSES[:len(probs)], x12k)
            res.label, res.confidence = label, conf
        t25 = time.perf_counter()
        res.timings.update(spectrogram=t1 - t0, classify=t2 - t1, occupancy=t25 - t2)
        deferred = False
        if self.label_mode:
            res.decodes, deferred = self.route(label if conf >= self.min_conf else "unknown",
                                               x12k, res)
        t3 = time.perf_counter()
        wid = self.db.log_window(utc_start, label, conf, probs, res.decodes, res.freq_hz,
                                 res.bw_hz, res.snr_db, dial)
        res.timings["db"] = time.perf_counter() - t3
        if deferred:
            self.fldigi_jobs.submit(self._fldigi_job, wid, label, conf, x12k, res,
                                    on_drop=lambda why: self._fldigi_dropped(wid, label, conf,
                                                                             res, why))
        elif self.explainer is not None:
            self._submit_explain(wid, label, conf, res)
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
        self.llm_pool = JobQueue("llm", maxsize=4, max_age=30.0)
        if self.label_mode and self.fldigi is not None:
            self.fldigi_jobs = JobQueue("fldigi", maxsize=1, max_age=30.0)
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
            if self.fldigi_jobs is not None:
                self.fldigi_jobs.shutdown()
            self.llm_pool.shutdown()


_SKIP_TEXT = {
    "before_start": "began before capture started",
    "overwritten": "already overwritten in the ring buffer (processing fell behind)",
    "pending": f"audio still missing {Pipeline.RETRY_S:.0f} s after the window end "
               "(input overflow or a stalled device)",
    "no_audio": "no audio callback yet",
    "invalid": "window longer than the ring buffer",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default="sigint.sqlite")
    ap.add_argument("--device")
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--wav", nargs="*")
    ap.add_argument("--ollama-model", default="llama3.2:3b")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--label-mode", action="store_true",
                    help="opt-in: also run content decoders to label training data")
    ap.add_argument("--dial-hz", type=float, help="rig dial frequency, stored with each window")
    ap.add_argument("--fldigi-sink", default="radio",
                    help="label mode: PulseAudio sink the window is played into; set fldigi's "
                         "audio capture to this sink's monitor")
    ap.add_argument("--llm-deadline", type=float, default=45.0,
                    help="seconds for all Ollama attempts of one window together")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    from .model import Classifier
    from .fldigi_client import FldigiClient
    whisper = fl = None
    if a.label_mode:
        fl = FldigiClient()
        fl = fl if fl.ping() else None
        try:
            whisper = decoders.WhisperDecoder(a.whisper)
        except Exception as e:
            log.warning("whisper unavailable: %s", e)
    p = Pipeline(Classifier(a.model), Log(a.db),
                 None if a.no_llm else Explainer(a.ollama_model, deadline=a.llm_deadline),
                 whisper, fl, label_mode=a.label_mode, dial_hz=a.dial_hz,
                 fldigi_sink=a.fldigi_sink)
    if a.wav:
        for f in a.wav:
            x, fs = sf.read(f, dtype="float32")
            x = slicer.to_12k(x if x.ndim == 1 else x.mean(1), fs)
            r = p.process(x, time.time())
            print(f, r.label, f"{r.confidence:.2f}", r.freq_hz, r.bw_hz,
                  [d.text for d in r.decodes] if a.label_mode else "", r.explanation)
    else:
        from .capture import AudioCapture
        p.run_live(AudioCapture(device=a.device, samplerate=a.samplerate))


if __name__ == "__main__":
    main()
