"""Generate synthetic spectrogram datasets.

usage: python stress/make_dataset.py N_PER_CLASS MODE

Every MODE has an explicit, bounded class list (issue #10: the old open-ended slices such as
CLASSES[26:] silently grew with every new batch). The class names, their indices in
synth.CLASSES, the seeds, SNR range and fldigi split are stored in each .npz (`classes`,
`class_idx`, `meta`), and stress/train.py checks them.

Training windows use the fldigi "train" takes and validation windows the held-out "val" takes
(sigint/synth_fldigi.py), so validation never sees a take that training windows were cut from.
All other generators make every window from its own seed, so their train and val windows are
independent by construction (train seeds seed0 + class*100000 + k, val seeds from seed0 * 10**7).
The run_all.py test windows use the rng seeded 5,000,000 + seed and the fldigi "test" takes.

MODE   classes                        features  train / val seed  SNR (dB)   files
full   all of synth.CLASSES (76)      3-ch      16 / 16*10**7     -16..15    train_full_NN, val_full_NN (8-class shards)
ood    outliers (sigint/synth_ood.py) 3-ch      17                0..30      ood_train (N per kind)
mc     CLASSES[0:33]                  3-ch      9 / 9*10**7       -16..15    train_mc, val_mc
mc6    CLASSES[33:38]  (batch 6)      3-ch      9                 -16..15    *_mc_b6
mc7    CLASSES[38:43]  (batch 7)      3-ch      9                 -16..15    *_mc_b7
mc8    CLASSES[43:48]  (batch 8)      3-ch      10                -16..15    *_mc_b8
mc9    CLASSES[48:55]  (batch 9)      3-ch      11                -16..15    *_mc_b9
mc10   CLASSES[55:61]  (batch 10)     3-ch      12                -16..15    *_mc_b10
mc11   CLASSES[61:66]  (batch 11)     3-ch      13                -16..15    *_mc_b11
mc14   CLASSES[66:71]  (batch 14)     3-ch      14                -16..15    *_mc_b14
mc15   CLASSES[71:76]  (batch 15)     3-ch      15                -16..15    *_mc_b15
v1     CLASSES[0:6]    (first model)  1-ch      1                 -20..15    train, val
batch2 CLASSES[6:13]                  1-ch      2                 -20..15    *_b2
batch3 CLASSES[13:21]                 1-ch      3                 -20..15    *_b3
batch4 CLASSES[21:26]                 1-ch      4                 -20..15    *_b4
batch5 CLASSES[26:33]                 1-ch      5                 -20..15    *_b5

The fldigi takes (data/fldigi_tx/{train,test}) are not in the repository; record them with
stress/record_fldigi.py. SIGINT_FLDIGI_HOLDOUT=0 reproduces the pre-v0.13.11 datasets exactly
(validation then shares takes with training).
"""
import json, os, sys, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigint import synth, features, synth_fldigi

C = synth.CLASSES
# name -> (class list, mc features, train seed, val seed, snr_lo, snr_hi, file suffix)
MODES = {
    "full": (list(C), True, 16, 16 * 10**7, -16, 15, "_full"),
    "mc": (C[0:33], True, 9, 9 * 10**7, -16, 15, "_mc"),
    "mc6": (C[33:38], True, 9, 9 * 10**7, -16, 15, "_mc_b6"),
    "mc7": (C[38:43], True, 9, 9 * 10**7, -16, 15, "_mc_b7"),
    "mc8": (C[43:48], True, 10, 10 * 10**7, -16, 15, "_mc_b8"),
    "mc9": (C[48:55], True, 11, 11 * 10**7, -16, 15, "_mc_b9"),
    "mc10": (C[55:61], True, 12, 12 * 10**7, -16, 15, "_mc_b10"),
    "mc11": (C[61:66], True, 13, 13 * 10**7, -16, 15, "_mc_b11"),
    "mc14": (C[66:71], True, 14, 14 * 10**7, -16, 15, "_mc_b14"),
    "mc15": (C[71:76], True, 15, 15 * 10**7, -16, 15, "_mc_b15"),
    "v1": (C[0:6], False, 1, 10**7, -20, 15, ""),
    "batch2": (C[6:13], False, 2, 2 * 10**7, -20, 15, "_b2"),
    "batch3": (C[13:21], False, 3, 3 * 10**7, -20, 15, "_b3"),
    "batch4": (C[21:26], False, 4, 4 * 10**7, -20, 15, "_b4"),
    "batch5": (C[26:33], False, 5, 5 * 10**7, -20, 15, "_b5"),
}
SHARD = 8   # classes per file when a mode has more (memory)
FLDIGI = set(C[13:21]) | {"sitorb", "psk8", "ifkp", "pskr", "mcpsk", "ofdm"}


def _check_modes():
    for name, (cls, *_rest) in MODES.items():
        assert cls and len(set(cls)) == len(cls), name
        assert all(c in C for c in cls), name
_check_modes()


def one(args):
    label, seed, snr, mc, split = args
    os.environ["SIGINT_FLDIGI_SPLIT"] = split     # per job: pool workers serve train and val
    rng = np.random.default_rng(seed)
    x, meta = synth.generate(label, rng, snr)
    return features.spectrogram_mc(x).astype(np.float16) if mc else features.spectrogram(x)


def build(n_per_class, seed0, snr_lo, snr_hi, out, classes, mc, split):
    jobs, ys, snrs = [], [], []
    rng = np.random.default_rng(seed0)
    for c in classes:
        ci = C.index(c)
        for k in range(n_per_class):
            snr = float(rng.uniform(snr_lo, snr_hi))
            jobs.append((c, seed0 + ci * 100000 + k, snr, mc, split)); ys.append(ci); snrs.append(snr)
    t = time.time()
    # fill a preallocated array (a list + np.stack needed 2x the dataset in RAM and was
    # OOM-killed once the fldigi takes grew 5x)
    X = None
    with Pool(4) as p:
        for i, s in enumerate(p.imap(one, jobs, chunksize=8)):
            if X is None:
                X = np.empty((len(jobs),) + s.shape, s.dtype)
            X[i] = s
    meta = dict(classes=list(classes), split=split, seed0=seed0, n_per_class=n_per_class,
                snr=[snr_lo, snr_hi], features="mc3-v1" if mc else "spec1-v1",
                fldigi_holdout=os.environ.get("SIGINT_FLDIGI_HOLDOUT", "1") != "0",
                version=open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION")).read().strip())
    np.savez_compressed(out, X=X, y=np.array(ys), snr=np.array(snrs),
                        classes=np.array(classes), class_idx=np.array([C.index(c) for c in classes]),
                        meta=json.dumps(meta))
    print(out, X.shape, f"{time.time()-t:.1f}s", flush=True)


def _ood(args):
    from sigint import synth_ood
    kind, seed = args
    x, _ = synth_ood.generate(kind, np.random.default_rng(seed))
    return features.spectrogram_mc(x).astype(np.float16)


def build_ood(n_per_kind, seed0, out):
    """Outlier windows for outlier exposure in stress/train.py (SIGINT_OE=...; issue #2/#4)."""
    from sigint import synth_ood
    jobs = [(k, seed0 + i * 100000 + j) for i, k in enumerate(synth_ood.TRAIN_KINDS)
            for j in range(n_per_kind)]
    with Pool(4) as p:
        X = np.stack(list(p.imap(_ood, jobs, chunksize=8)))
    np.savez_compressed(out, X=X, kind=np.array([k for k, _ in jobs]),
                        meta=json.dumps(dict(kinds=list(synth_ood.TRAIN_KINDS), seed0=seed0)))
    print(out, X.shape, flush=True)


def main(argv):
    if len(argv) >= 2 and argv[1] == "ood":
        os.makedirs("data", exist_ok=True)
        build_ood(int(argv[0]), 17, "data/ood_train.npz")
        return
    if len(argv) < 2 or argv[1] not in MODES:
        sys.exit(f"usage: make_dataset.py N_PER_CLASS MODE   (MODE one of {', '.join(MODES)})")
    n = int(argv[0])
    cls, mc, s_tr, s_va, lo, hi, suf = MODES[argv[1]]
    if any(c in FLDIGI for c in cls):
        counts = synth_fldigi.check_splits([c for c in cls if c in FLDIGI])
        print("fldigi takes per split:", {f"{c}/{s}": k for (c, s), k in counts.items()}, flush=True)
    os.makedirs("data", exist_ok=True)
    if len(cls) > SHARD:
        # one 76-class file is ~8 GB in RAM (float16) and was OOM-killed: write shards of SHARD
        # classes, data/train_full_00.npz ...; stress/train.py loads them all
        for k in range(0, len(cls), SHARD):
            part = cls[k:k + SHARD]
            build(n, s_tr, lo, hi, f"data/train{suf}_{k // SHARD:02d}.npz", part, mc, "train")
            build(100, s_va, lo, hi, f"data/val{suf}_{k // SHARD:02d}.npz", part, mc, "val")
        return
    build(n, s_tr, lo, hi, f"data/train{suf}.npz", cls, mc, "train")
    build(100, s_va, lo, hi, f"data/val{suf}.npz", cls, mc, "val")


if __name__ == "__main__":
    main(sys.argv[1:])
