"""Issue #13 check with a real fldigi: label-mode decode_fldigi() must return the text of the
window it was given, and nothing from the window before.

Needs fldigi running with XML-RPC on 127.0.0.1:7362 and capturing from the monitor of the
PulseAudio sink "radio" (PULSE_SOURCE=radio.monitor), as in the other fldigi stress tests.
For each mode, n 15 s windows with random text at SNR -15..15 dB (synth.add_awgn) are passed
through sigint.decoders.decode_fldigi with the carrier left to estimate_carrier().

Usage: python stress/verify_issue13_fldigi.py [n] [seed]  -> results/issue13_fldigi_seed<seed>.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sigint import decoders, synth  # noqa: E402
from sigint.fldigi_client import FldigiClient  # noqa: E402


def lev_semiglobal(ref: str, hyp: str) -> int:
    """Edit distance of ref against the best-matching substring of hyp (as stress/run_all.py)."""
    n, m = len(ref), len(hyp)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ref[i - 1] != hyp[j - 1]))
        prev = cur
    return min(prev)


def window(label, rng):
    fc = float(rng.uniform(700, 2300))
    if label == "psk31":
        words = ["cq", "de", "test", "name", "qth", "tnx", "73", "rig", "ant"]
        text = " ".join(rng.choice(words, 3)) + " " + synth.random_call(rng).lower()
        s = synth.gen_psk31_clean(text, fc)
    else:
        words = ["CQ", "DE", "TEST", "QTH", "RST", "599", "TU", "73", "NAME"]
        text = " ".join(rng.choice(words, 4)) + " " + synth.random_call(rng)
        s = synth.gen_rtty_clean(text, fc)
    s = s / np.sqrt(np.mean(s[np.abs(s) > 0] ** 2))
    n = 15 * 12000
    x = np.zeros(n)
    x[6000:6000 + min(len(s), n - 6000)] = s[:n - 6000]
    return x, text, fc


def run(label, n, seed, cl):
    rng = np.random.default_rng(seed + (1 if label == "rtty" else 2))
    rows, prev_ref = [], None
    for it in range(n):
        snr = float(rng.uniform(-15, 15))
        x, text, fc = window(label, rng)
        x = synth.add_awgn(x, snr, rng, sig_rms=1.0)
        t = time.perf_counter()
        out = decoders.decode_fldigi(cl, label, x.astype(np.float32))
        dt = time.perf_counter() - t
        hyp = out[0].text if out else ""
        ref = text if label == "psk31" else text.upper()
        h = hyp if label == "psk31" else hyp.upper()
        cer = lev_semiglobal(ref, h) / len(ref)
        # leak: the previous window's text decodes better against this hyp than this one's
        leak = bool(prev_ref) and h and lev_semiglobal(prev_ref, h) / len(prev_ref) < 0.1
        rows.append(dict(snr=snr, fc=fc, carrier=out[0].freq if out else None, cer=cer,
                         leak=leak, secs=dt))
        prev_ref = ref
    good = [r for r in rows if r["snr"] >= 0]
    return dict(n=n, mean_cer=float(np.mean([r["cer"] for r in rows])),
                usable_cer_le_10pct=sum(r["cer"] <= 0.1 for r in rows) / n,
                usable_cer_le_10pct_snr_ge_0=sum(r["cer"] <= 0.1 for r in good) / max(1, len(good)),
                n_snr_ge_0=len(good),
                previous_window_text_found=sum(r["leak"] for r in rows),
                carrier_err_hz_median=float(np.median([abs(r["carrier"] - r["fc"])
                                                       for r in rows if r["carrier"]])),
                secs_per_window=float(np.mean([r["secs"] for r in rows])))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    cl = FldigiClient()
    if not cl.ping():
        sys.exit("fldigi not reachable on 127.0.0.1:7362")
    res = dict(fldigi=cl.ping(), seed=seed, psk31=run("psk31", n, seed, cl),
               rtty=run("rtty", n, seed, cl))
    out = os.path.join(ROOT, "results", f"issue13_fldigi_seed{seed}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
