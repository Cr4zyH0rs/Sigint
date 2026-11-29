"""Issue #9 check: false occupied bands on signal-free noise, and signal measurements, for the
old global-percentile floor (passband=False) and the passband floor (passband=True).

(a) Noise only, through no filter, the issue's filters (Butterworth 4 200-3000 Hz, order 8
    300-2700 Hz, lfilter) and the random receiver filter of sigint/synth.py, measured with the
    occupancy settings of every label: share of windows that report a band.
(b) Every non-noise class at SNR 0..+15 dB (receiver filter on, as generated): share of windows
    where no band is found, and median |centre error| against the generator's `centre`.
Output: results/occupancy_check.json.  usage: python stress/occupancy_check.py N
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.signal import butter, lfilter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SIGINT_FLDIGI_SPLIT", "test")
from sigint import features, synth

FS = 12000
METHODS = [False, True]   # old global floor, new floor (features.floor_wide)
FILTERS = {"none": None, "bw4_200_3000": butter(4, [200, 3000], "band", fs=FS),
           "bw8_300_2700": butter(8, [300, 2700], "band", fs=FS), "rx_random": "rx"}


def noise_job(args):
    fname, seed = args
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, synth.N_WIN)
    f = FILTERS[fname]
    if f == "rx":
        w, _ = synth.receiver_filter(w, rng, dict(rx="butter", lo=float(rng.uniform(*synth.RX_LO)),
                                                  hi=float(rng.uniform(*synth.RX_HI)),
                                                  order=int(rng.choice(synth.RX_ORDERS))))
    elif f is not None:
        w = lfilter(*f, w)
    out = {}
    for lab in sorted(set(synth.CLASSES) - {"noise"}):
        out[lab] = [features.occupancy_for(lab, w, passband=pb)[0] is not None for pb in METHODS]
    return fname, out


def sig_job(args):
    lab, seed, snr = args
    rng = np.random.default_rng(seed)
    x, meta = synth.generate(lab, rng, snr)
    c = meta.get("centre", meta.get("f0")) if isinstance(meta, dict) else None
    res = []
    for pb in METHODS:
        fc, bw, _ = features.occupancy_for(lab, x, passband=pb)
        res.append((fc, bw))
    return lab, c, res


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    labs = sorted(set(synth.CLASSES) - {"noise"})
    with Pool(4) as pool:
        nz = list(pool.imap(noise_job, [(f, 7_000_000 + i * 1000 + k) for i, f in enumerate(FILTERS) for k in range(n)]))
        rng = np.random.default_rng(9_000_009)
        sj = [(l, 9_000_009 + i * 1000 + k, float(rng.uniform(0, 15))) for i, l in enumerate(labs) for k in range(n)]
        sg = list(pool.imap(sig_job, sj, chunksize=2))
    noise = {}
    for f in FILTERS:
        rows = [o for fn, o in nz if fn == f]
        noise[f] = {lab: {str(m): sum(r[lab][k] for r in rows) / len(rows) for k, m in enumerate(METHODS)}
                    for lab in labs}
    sig = {}
    for lab in labs:
        rr = [r for r in sg if r[0] == lab]
        d = {}
        for k, name in enumerate(map(str, METHODS)):
            found = [(c, r[k]) for _, c, r in rr if r[k][0] is not None]
            err = [abs(r[0] - c) for c, r in found if c is not None]
            d[name] = dict(miss=1 - len(found) / len(rr), median_centre_err_hz=float(np.median(err)) if err else None,
                           median_bw_hz=float(np.median([r[1] for _, r in found])) if found else None)
        sig[lab] = d
    summ = {f: {str(m): float(np.mean([v[str(m)] for v in noise[f].values()])) for m in METHODS} for f in FILTERS}
    new = str(METHODS[-1])
    worse = {l: v for l, v in sig.items() if v[new]["miss"] > v["False"]["miss"] + 1e-9 or
             (v[new]["median_centre_err_hz"] or 0) > (v["False"]["median_centre_err_hz"] or 0) + 25}
    json.dump(dict(n=n, noise_false_band_share=summ, noise_by_label=noise, signals=sig, signals_worse=worse),
              open("results/occupancy_check.json", "w"), indent=1)
    print("false band share on noise (mean over labels):", json.dumps(summ))
    for m in METHODS:
        m = str(m)
        print(m, "signal miss", round(float(np.mean([v[m]["miss"] for v in sig.values()])), 3),
              "median centre err", round(float(np.median([v[m]["median_centre_err_hz"] for v in sig.values() if v[m]["median_centre_err_hz"] is not None])), 1),
              "labels with miss > 0.2:", sorted(l for l, v in sig.items() if v[m]["miss"] > 0.2))


if __name__ == "__main__":
    main()
