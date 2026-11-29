"""Issue #3: frozen off-air benchmark. Never tune on it.

The set is a folder of real recordings off the receiver (12 kHz or any rate; mono or stereo)
plus data/offair/manifest.csv, one row per labelled stretch:

    file,start_s,end_s,label,dial_hz,rig_mode,source,notes
    20261205_140000.wav,0,60,ft8,14074000,USB,own IC-7300,"WSJT-X decoded it"

- label: a model class name (sigint/synth.py CLASSES), "noise", or "other" (a real signal
  the model has no class for; the right answer for it is "unknown").
- The label must come from something other than this classifier: the mode's own decoder
  (WSJT-X, fldigi, ...), a published schedule (WWV, NAVTEX, CHU), or the sender's own log.
- Freezing: the first run writes data/offair/FROZEN with the SHA-256 of the manifest and of
  every listed file. Later runs refuse to score if any of them changed, unless --refreeze is
  given, which must be recorded in CHANGELOG.md. Model or threshold choices must never be
  made on this set: score it once per released model and report the number as it comes.

Each labelled stretch is cut into 15 s windows (sigint/pipeline.wav_windows); a window counts
only if it lies fully inside [start_s, end_s]. Windows run through the full live path
(Pipeline.process: band plan, signature checks, confidence gate) with the row's dial and mode.
Output: results/offair_TAG.json with overall accuracy, per-class recall/precision with 95 %
Wilson intervals (stress/eval_report.py), and every window's true/predicted label.
The audio is only classified; nothing is decoded or stored beyond the labels.

usage: python stress/offair_eval.py MODEL TAG [--dir data/offair] [--refreeze]
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(d):
    with open(os.path.join(d, "manifest.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"file", "start_s", "end_s", "label"}
    for i, r in enumerate(rows, 2):
        if not need <= set(k for k, v in r.items() if v not in (None, "")):
            raise SystemExit(f"manifest.csv line {i}: needs {sorted(need)}")
        if float(r["end_s"]) - float(r["start_s"]) < 15:
            raise SystemExit(f"manifest.csv line {i}: stretch shorter than one 15 s window")
    return rows


def fingerprint(d, rows):
    files = sorted({r["file"] for r in rows})
    return {"manifest.csv": sha256(os.path.join(d, "manifest.csv")),
            **{f: sha256(os.path.join(d, f)) for f in files}}


def check_frozen(d, fp, refreeze=False):
    path = os.path.join(d, "FROZEN")
    if refreeze or not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(fp, f, indent=1, sort_keys=True)
        return "frozen now"
    old = json.load(open(path))
    if old != fp:
        changed = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
        raise SystemExit(f"off-air set changed since it was frozen: {changed}. "
                         "Use --refreeze only for a new release of the set, and log it.")
    return "unchanged"


def windows(d, rows):
    import soundfile as sf
    from sigint import pipeline, slicer
    cache = {}
    for r in rows:
        f = r["file"]
        if f not in cache:
            x, fs = sf.read(os.path.join(d, f), dtype="float32", always_2d=True)
            cache[f] = slicer.to_12k(x.mean(1), fs)
        x = cache[f]
        a, b = float(r["start_s"]), float(r["end_s"])
        seg = x[int(a * slicer.OUT_FS):int(b * slicer.OUT_FS)]
        for t, w in pipeline.wav_windows(seg, a):
            yield r, t, w


def score(pairs, classes):
    from eval_report import wilson
    labs = sorted(set(classes) | {t for t, _ in pairs} | {p for _, p in pairs})
    per = {}
    for c in labs:
        sup = sum(t == c for t, _ in pairs)
        called = sum(p == c for _, p in pairs)
        tp = sum(t == c == p for t, p in pairs)
        if sup or called:
            per[c] = {"support": sup, "recall": tp / sup if sup else None,
                      "recall_ci95": wilson(tp, sup), "called": called,
                      "precision": tp / called if called else None,
                      "precision_ci95": wilson(tp, called)}
    ok = sum(t == p for t, p in pairs)
    return {"windows": len(pairs), "accuracy": ok / len(pairs) if pairs else None,
            "accuracy_ci95": wilson(ok, len(pairs)), "per_class": per}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tag")
    ap.add_argument("--dir", default="data/offair")
    ap.add_argument("--refreeze", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sigint.db import Log
    from sigint.model import Classifier
    from sigint.pipeline import Pipeline, UNKNOWN
    rows = load_manifest(a.dir)
    state = check_frozen(a.dir, fingerprint(a.dir, rows), a.refreeze)
    clf = Classifier(a.model)
    with tempfile.TemporaryDirectory() as tmp:
        p = Pipeline(clf, Log(os.path.join(tmp, "offair.sqlite")), None)
        out, pairs = [], []
        for r, t, w in windows(a.dir, rows):
            dial = float(r["dial_hz"]) if r.get("dial_hz") else None
            res = p.process(w, t, dial, r.get("rig_mode") or None)
            truth = UNKNOWN if r["label"] == "other" else r["label"]
            pairs.append((truth, res.label))
            out.append({"file": r["file"], "t": t, "true": r["label"], "pred": res.label,
                        "clf_label": res.clf_label, "clf_confidence": res.clf_confidence,
                        "steps": res.steps, "source": r.get("source")})
    res = {"model": a.model, "set": a.dir, "frozen": state, **score(pairs, clf.classes),
           "windows_detail": out}
    os.makedirs("results", exist_ok=True)
    path = f"results/offair_{a.tag}.json"
    json.dump(res, open(path, "w"), indent=1)
    print(f"{path}: {res['accuracy']} on {res['windows']} windows ({state})")


if __name__ == "__main__":
    main()
