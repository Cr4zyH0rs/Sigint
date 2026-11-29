"""Issue #2 check: does the model still work when every window is band-limited by a receiver?

The same windows are classified in three conditions (as in the issue): raw generator output
(SIGINT_RXFILTER=0: white noise to 6 kHz), the old noise-class filter (Butterworth order 4,
200-3000 Hz, scipy lfilter), and a steeper 300-2700 Hz order-8 filter. Also signal-free noise:
unfiltered white noise and the same noise through both filters. Output: results/rx_filter_check_TAG.json.

usage: python stress/rx_filter_check.py N_PER_CLASS MODEL TAG
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.signal import butter, lfilter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["SIGINT_RXFILTER"] = "0"
os.environ.setdefault("SIGINT_FLDIGI_SPLIT", "test")
from sigint import synth, features

FS = 12000
COND = {"raw": None, "bw4_200_3000": butter(4, [200, 3000], "band", fs=FS),
        "bw8_300_2700": butter(8, [300, 2700], "band", fs=FS)}
SEED = 2_000_002


def feats(job):
    label, seed, snr = job
    rng = np.random.default_rng(seed)
    if label == "white_noise":
        x = rng.normal(0, 0.1, synth.N_WIN)
    else:
        x, _ = synth.generate(label, rng, snr)
    out = {}
    for name, ba in COND.items():
        y = x if ba is None else lfilter(*ba, x)
        y = (y / (np.std(y) + 1e-12) * 0.1).astype(np.float32)
        out[name] = features.spectrogram_mc(y)
    return label, snr, out


def main():
    n, model, tag = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    import torch
    from sigint.model import Classifier
    clf = Classifier(model)
    C = [c for c in clf.classes if c != "noise"]
    rng = np.random.default_rng(SEED)
    jobs = [(c, SEED + i * 1000 + k, float(rng.uniform(0, 15))) for i, c in enumerate(C) for k in range(n)]
    jobs += [("white_noise", SEED + 900_000 + k, None) for k in range(12)]
    rows = []
    with Pool(4) as pool:
        for label, snr, out in pool.imap(feats, jobs, chunksize=4):
            r = dict(true=label, snr=snr)
            for name, s in out.items():
                lab, p, _ = clf.predict(s)
                r[name] = [lab, round(p, 3)]
            rows.append(r)
    sig = [r for r in rows if r["true"] != "white_noise"]
    noise = [r for r in rows if r["true"] == "white_noise"]
    summ = {}
    for name in COND:
        summ[name] = dict(correct=sum(r[name][0] == r["true"] for r in sig), n=len(sig),
                          called_noise=sum(r[name][0] == "noise" for r in sig),
                          noise_called_noise=sum(r[name][0] == "noise" for r in noise), n_noise=len(noise))
    zero = {name: sorted({r["true"] for r in sig} - {r["true"] for r in sig if r[name][0] == r["true"]})
            for name in COND}
    json.dump(dict(model=model, n_per_class=n, seed=SEED, summary=summ, classes_with_0_correct=zero,
                   rows=rows), open(f"results/rx_filter_check_{tag}.json", "w"), indent=0)
    print(json.dumps(summ, indent=1)); print({k: len(v) for k, v in zero.items()})


if __name__ == "__main__":
    main()
