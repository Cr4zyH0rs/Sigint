"""Issue #8: measure every post-classifier step of the live path on the same windows.

For each window (run_all.py-style test seed, every class of the model, SNR -20..+15 dB) the
classifier output is taken once, then each step of sigint/pipeline.process is applied alone and
all together, in pipeline order: band plan (bandplan.reweight), ACF (acf.reweight), signature
checks (signature.reweight), confidence gate (pipeline.MIN_CONF). Reported per step: windows fixed,
windows broken, accuracy, and for the band plan the false-negative rate on legitimate off-plan
signals.

Dial model: a mode with a frequency list is on one of its listed dials 70 % of the time and
anywhere 1.8-30 MHz otherwise (off-plan but legitimate, e.g. DXpeditions, 60 m); a mode
without a list is next to a listed dial 30 % of the time. This is still synthetic, not real dial
data. Output: results/production_check_TAG.json.

"live" is the path pipeline.process runs from v0.13.14 (no ACF, confidence gate on the classifier's
own probability). In runs saved before it existed, --resummarize derives it from the stored steps
(exact except where the band plan changed the label; those rows are left out of "live").

usage: python stress/production_check.py N MODEL TAG
       python stress/production_check.py --resummarize results/production_check_TAG.json
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SIGINT_FLDIGI_SPLIT", "test")
from sigint import acf, bandplan, features, signature, synth
from sigint.pipeline import MIN_CONF, UNKNOWN

SEED = 5_000_005 + 8


def gen(job):
    c, seed, snr = job
    rng = np.random.default_rng(seed)
    x, _ = synth.generate(c, rng, snr)
    planned = list(bandplan.DIALS_MHZ)
    if c in bandplan.DIALS_MHZ:
        on = rng.random() < 0.7
        dial = float(rng.choice(bandplan.DIALS_MHZ[c])) * 1e6 if on else float(rng.uniform(1.8e6, 30e6))
    else:
        on = None
        dial = (float(rng.choice(bandplan.DIALS_MHZ[str(rng.choice(planned))])) * 1e6
                if rng.random() < 0.3 else float(rng.uniform(1.8e6, 30e6)))
    return c, snr, dial, on, x, features.spectrogram_mc(x)


def steps(clf, x, spec, dial):
    C = clf.classes
    lab0, p0, probs0 = clf.predict(spec)
    fc = features.occupancy_for(lab0, x)[0] if lab0 != "noise" else None
    out = {"classifier": (lab0, p0)}
    lb, pb, qb = bandplan.reweight(probs0, C, dial, fc) if fc is not None else (lab0, p0, probs0)
    out["bandplan_only"] = (lb, pb)
    la, pa, _, _ = acf.reweight(lab0, probs0, C, x, fc) if lab0 in acf.WIDE_MIL else (lab0, p0, probs0, None)
    out["acf_only"] = (la, pa)
    ls, ps, _, _ = signature.reweight(lab0, probs0, C, x) if lab0 in signature.CHECKED else (lab0, p0, probs0, None)
    out["signature_only"] = (ls, ps)
    out["gate_only"] = (lab0 if p0 >= MIN_CONF else UNKNOWN, p0)
    # full path, in pipeline order
    lab, p, q = lb, pb, qb
    if lab in acf.WIDE_MIL:
        lab, p, q, _ = acf.reweight(lab, q, C, x, fc)
    if lab in signature.CHECKED:
        lab, p, q, _ = signature.reweight(lab, q, C, x)
    out["full_no_gate"] = (lab, p)
    out["full"] = (lab if p >= MIN_CONF or lab == UNKNOWN else UNKNOWN, p)
    out["full_without_acf"] = None   # filled below
    lab, p, q = lb, pb, qb
    if lab in signature.CHECKED:
        lab, p, q, _ = signature.reweight(lab, q, C, x)
    out["full_without_acf"] = (lab if p >= MIN_CONF or lab == UNKNOWN else UNKNOWN, p)
    lab, p, q = lab0, p0, probs0
    if lab in signature.CHECKED:
        lab, p, q, _ = signature.reweight(lab, q, C, x)
    out["full_without_acf_bandplan"] = (lab if p >= MIN_CONF or lab == UNKNOWN else UNKNOWN, p)
    # the live path from v0.13.14: no ACF, gate on the classifier's own confidence (issue #8)
    lab, p, q = lb, pb, qb
    if lab in signature.CHECKED:
        lab, p, q, _ = signature.reweight(lab, q, C, x)
    out["live"] = (lab if p0 >= MIN_CONF or lab == UNKNOWN else UNKNOWN, p)
    return out


def main():
    if sys.argv[1] == "--resummarize":   # recompute the summary of a saved run, no re-generation
        d = json.load(open(sys.argv[2]))
        os.environ["SIGINT_RXFILTER"] = d.get("rxfilter", "1")
        tag = os.path.basename(sys.argv[2])[len("production_check_"):-len(".json")]
        return summarize(d["rows"], d["model"], d["n_per_class"], tag)
    n, model, tag = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    from sigint.model import Classifier
    clf = Classifier(model)
    rng = np.random.default_rng(SEED)
    jobs = [(c, SEED + i * 1000 + k, float(rng.uniform(-20, 15))) for i, c in enumerate(clf.classes) for k in range(n)]
    rows = []
    with Pool(3) as pool:
        for c, snr, dial, on, x, spec in pool.imap(gen, jobs, chunksize=2):
            o = steps(clf, x, spec, dial)
            rows.append(dict(true=c, snr=snr, dial=dial, on_plan=on, **{k: [v[0], round(float(v[1]), 4)] for k, v in o.items()}))
    summarize(rows, model, n, tag)


def derive_live(r):
    """For rows saved before the "live" variant existed: no ACF, signature check on the band-plan
    output, gate on the classifier's confidence. Exact when the band plan did not change the
    label (then the signature step saw the classifier's label, as in "signature_only")."""
    if r["bandplan_only"][0] != r["classifier"][0]:
        return None
    lab, p = r["signature_only"]
    return [lab if r["classifier"][1] >= MIN_CONF or lab == UNKNOWN else UNKNOWN, p]


def summarize(rows, model, n, tag):
    def summ(rs, key):
        rs = [r for r in rs if r.get(key) is not None]
        acc = sum(r[key][0] == r["true"] for r in rs) / len(rs)
        fixed = sum(r[key][0] == r["true"] != r["classifier"][0] for r in rs)
        broken = sum(r["classifier"][0] == r["true"] != r[key][0] for r in rs)
        unk = sum(r[key][0] == UNKNOWN for r in rs)
        wrong = sum(r[key][0] not in (r["true"], UNKNOWN) for r in rs)
        return dict(n=len(rs), acc=acc, fixed=fixed, broken=broken, unknown=unk, wrong_label=wrong)
    derived = "live" not in rows[0] or any(r.get("live_derived") for r in rows)
    if "live" not in rows[0]:
        for r in rows:
            r["live"], r["live_derived"] = derive_live(r), True
    keys = [k for k in rows[0] if isinstance(rows[0][k], list) or k == "live"]
    res = {}
    for name, sel in (("all", lambda r: True), ("snr_ge_m10", lambda r: r["snr"] >= -10), ("snr_ge_0", lambda r: r["snr"] >= 0)):
        rs = [r for r in rows if sel(r)]
        res[name] = {k: summ(rs, k) for k in keys}
    off = [r for r in rows if r["on_plan"] is False and r["classifier"][0] == r["true"]]
    on = [r for r in rows if r["on_plan"] is True and r["classifier"][0] == r["true"]]
    res["bandplan_offplan_false_negative"] = dict(
        n=len(off), lost=sum(r["bandplan_only"][0] != r["true"] for r in off),
        rate=sum(r["bandplan_only"][0] != r["true"] for r in off) / max(1, len(off)),
        on_plan_lost=sum(r["bandplan_only"][0] != r["true"] for r in on), n_on=len(on))
    json.dump(dict(model=model, n_per_class=n, seed=SEED, live_derived=derived, rxfilter=os.environ.get("SIGINT_RXFILTER", "1"),
                   summary=res, rows=rows), open(f"results/production_check_{tag}.json", "w"), indent=0)
    for name in ("snr_ge_m10", "all"):
        print(name)
        for k, v in res[name].items():
            print(f"  {k:28s} acc {v['acc']:.4f} fixed {v['fixed']:4d} broken {v['broken']:4d} unknown {v['unknown']:4d} wrong {v['wrong_label']:4d}")
    print(json.dumps(res["bandplan_offplan_false_negative"]))


if __name__ == "__main__":
    main()
