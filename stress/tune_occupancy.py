"""Set the per-label baseline width for wide-mode occupancy (issue #9).

For every label whose occupancy settings use a global floor (local_floor_hz=0), N windows from a
TUNING seed (8,000,008; not the occupancy_check seed) at SNR +20..+25 dB with the receiver filter
OFF (flat white noise, so the global floor is the true noise level and the measured band is the
signal itself, not signal plus passband) are measured with the old global floor; the label's
opening width is 1.15 x the 95th-percentile bandwidth + 100 Hz, clipped to 600-3000 Hz. A band narrower than that width is lifted off the
baseline by the grey opening in features.floor_wide; a noise plateau wider than it is not.
Output: data/occupancy_open_hz.json.  usage: python stress/tune_occupancy.py N
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SIGINT_FLDIGI_SPLIT", "train")
os.environ["SIGINT_RXFILTER"] = "0"
from sigint import features, synth

SEED = 8_000_008


def job(args):
    lab, seed, snr = args
    x, _ = synth.generate(lab, np.random.default_rng(seed), snr)
    return lab, features.occupancy_for(lab, x, passband=False)[1]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    labs = sorted(l for l, a in features.OCCUPANCY_ARGS.items() if a.get("local_floor_hz", 600.0) == 0 and l != "ssb")
    rng = np.random.default_rng(SEED)
    jobs = [(l, SEED + i * 1000 + k, float(rng.uniform(20, 25))) for i, l in enumerate(labs) for k in range(n)]
    with Pool(4) as p:
        rows = list(p.imap(job, jobs, chunksize=2))
    out = {}
    for l in labs:
        bw = [b for lab, b in rows if lab == l and b is not None]
        p95 = float(np.percentile(bw, 95)) if bw else 3000.0
        out[l] = dict(open_hz=float(np.clip(1.15 * p95 + 100, 600, 3000)), bw_p95_hz=p95, n=len(bw))
    json.dump(dict(seed=SEED, n_per_label=n, labels=out), open("data/occupancy_open_hz.json", "w"), indent=1)
    for l, v in out.items():
        print(f"{l:14s} p95 {v['bw_p95_hz']:7.0f}  open {v['open_hz']:6.0f}")


if __name__ == "__main__":
    main()
