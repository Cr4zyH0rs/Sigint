"""Measure what a reject gate would cost and catch (issue #4).

For every class, windows from a TUNING seed (not the run_all.py test seed 5,000,005+) are
classified, and the top softmax probability, the energy score -logsumexp(logits) (Liu et al.,
"Energy-based Out-of-distribution Detection", NeurIPS 2020, https://arxiv.org/abs/2010.03759)
and the window level in dBFS are stored. The same is done for inputs that belong to no class
(silence, near-silence, unfiltered white noise, a steady carrier, an AM carrier with noise
sidebands, a linear sweep, mains hum). Output: results/reject_tune[_TAG].json.

usage: python stress/tune_reject.py N_PER_CLASS [MODEL] [TAG]
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SIGINT_FLDIGI_SPLIT", "train")   # tuning uses training takes
from sigint import synth, features

FS, N = 12000, 180000
SEED = 4_000_004


def probes(rng):
    """Inputs that are not any of the classes; ideal outcome: rejected."""
    t = np.arange(N) / FS
    out = {}
    out["zeros"] = np.zeros(N)
    out["near_silence_1e-7"] = rng.normal(0, 1e-7, N)
    out["near_silence_1e-6"] = rng.normal(0, 1e-6, N)
    out["white_noise"] = rng.normal(0, 0.1, N)
    f0 = rng.uniform(400, 2600)
    out["carrier"] = 0.1 * np.sin(2 * np.pi * f0 * t) + rng.normal(0, 0.01, N)
    # AM carrier with noise sidebands (an AM broadcast heard on USB): carrier * (1 + m*noise)
    from scipy.signal import butter, sosfiltfilt
    mod = sosfiltfilt(butter(4, 300, fs=FS, output="sos"), rng.normal(0, 1, N))
    out["am_noise_sidebands"] = 0.1 * np.sin(2 * np.pi * f0 * t) * (1 + 0.5 * mod / mod.std()) + rng.normal(0, 0.005, N)
    out["sweep"] = 0.1 * np.sin(2 * np.pi * (300 * t + (2400 / 30) * t ** 2))
    out["hum"] = 0.1 * sum(np.sin(2 * np.pi * 60 * k * t) / k for k in range(1, 8)) + rng.normal(0, 0.003, N)
    return {k: v.astype(np.float32) for k, v in out.items()}


def featurize(job):
    kind, label, seed, snr = job
    rng = np.random.default_rng(seed)
    if kind == "class":
        x, _ = synth.generate(label, rng, snr)
    else:
        x = probes(rng)[label]
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return kind, label, snr, 20 * np.log10(rms + 1e-12), features.spectrogram_mc(x)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    model = sys.argv[2] if len(sys.argv) > 2 else "data/resnet18_modes_b15_10.pt"
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    import torch
    from sigint.model import Classifier
    clf = Classifier(model)
    C = synth.CLASSES[:clf.model.fc.out_features]
    rng = np.random.default_rng(SEED)
    jobs = [("class", c, SEED + ci * 1000 + k, float(rng.uniform(-20, 15)))
            for ci, c in enumerate(C) for k in range(n)]
    jobs += [("probe", p, SEED + 900_000 + k, None) for p in probes(np.random.default_rng(0)) for k in range(max(4, n // 4))]
    rows = []
    with Pool(4) as pool:
        for kind, label, snr, dbfs, s in pool.imap(featurize, jobs, chunksize=4):
            with torch.no_grad():
                logits = clf.model(torch.from_numpy(s[None]))[0]
            p = torch.softmax(logits, 0).numpy()
            i = int(p.argmax())
            rows.append(dict(kind=kind, true=label, snr=snr, dbfs=dbfs, pred=C[i], p=float(p[i]),
                             energy=float(-torch.logsumexp(logits, 0))))
    json.dump(dict(model=model, seed=SEED, n_per_class=n, rows=rows),
              open(f"results/reject_tune{'_' + tag if tag else ''}.json", "w"), indent=0)
    summarize(rows)


def summarize(rows):
    cls = [r for r in rows if r["kind"] == "class"]
    pr = [r for r in rows if r["kind"] == "probe"]
    print("probes (pred, p):")
    for k in sorted({r["true"] for r in pr}):
        rr = [r for r in pr if r["true"] == k]
        print(f"  {k:20s} dBFS {np.mean([r['dbfs'] for r in rr]):7.1f}  "
              + ", ".join(f"{r['pred']}:{r['p']:.2f}" for r in rr[:6]))
    for th in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        ok = [r for r in cls if r["p"] >= th]
        hi = [r for r in cls if r["snr"] >= -10]
        hi_ok = [r for r in hi if r["p"] >= th]
        print(f"min_conf {th:.2f}: kept {len(ok)}/{len(cls)}; >=-10 dB kept {len(hi_ok)}/{len(hi)}, "
              f"correct among kept {np.mean([r['pred'] == r['true'] for r in hi_ok]):.4f}, "
              f"correct windows lost {sum(r['pred'] == r['true'] and r['p'] < th for r in hi)}, "
              f"wrong windows removed {sum(r['pred'] != r['true'] and r['p'] < th for r in hi)}; "
              f"probes rejected {sum(r['p'] < th for r in pr)}/{len(pr)}")


if __name__ == "__main__":
    main()
