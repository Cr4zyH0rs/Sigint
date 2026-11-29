"""Issue #3: report a classifier results file the way the issue asks.

Reads a stress/run_all.py classifier results JSON (its confusion matrix over ALL windows,
every SNR) and writes all-window accuracy, per-class recall and precision with 95 % Wilson
score intervals, and the classes with the lowest precision. Nothing is re-run.

Wilson interval: E. B. Wilson, "Probable inference, the law of succession, and statistical
inference", JASA 22 (1927) 209-212; formula as in
https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval

usage: python stress/eval_report.py results/classifier_b15_10_seed5.json [out.json]
"""
import json
import math
import sys

Z = 1.959964   # two-sided 95 %


def wilson(k, n, z=Z):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def report(res):
    labels, m = res["confusion"]["labels"], res["confusion"]["matrix"]
    rows = len(m)                      # true classes (no "unknown" row)
    n = sum(map(sum, m))
    correct = sum(m[i][i] for i in range(rows))
    per = {}
    for i in range(rows):
        tp = m[i][i]
        support = sum(m[i])
        called = sum(m[r][i] for r in range(rows))
        per[labels[i]] = {
            "support": support,
            "recall": tp / support if support else None,
            "recall_ci95": wilson(tp, support),
            "called": called,
            "precision": tp / called if called else None,
            "precision_ci95": wilson(tp, called),
        }
    unk = labels.index("unknown") if "unknown" in labels else None
    out = {
        "source": res.get("_path"),
        "windows": n,
        "accuracy_all": correct / n,
        "accuracy_all_ci95": wilson(correct, n),
        "unknown_all": sum(m[r][unk] for r in range(rows)) if unk is not None else 0,
        "accuracy_snr_ge_m10": res.get("acc_snr_ge_m10"),
        "n_snr_ge_m10": res.get("n_snr_ge_m10"),
        "accuracy_snr_ge_0": res.get("acc_snr_ge_0"),
        "acc_by_snr_signals_only": res.get("acc_by_snr_signals_only"),
        "per_class": per,
    }
    out["lowest_precision"] = sorted(
        ((k, v["precision"], v["precision_ci95"], v["called"]) for k, v in per.items()
         if v["precision"] is not None), key=lambda t: t[1])[:10]
    out["lowest_recall"] = sorted(
        ((k, v["recall"], v["recall_ci95"], v["support"]) for k, v in per.items()),
        key=lambda t: t[1])[:10]
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    res = json.load(open(argv[0]))
    res["_path"] = argv[0]
    out = report(res)
    if len(argv) > 1:
        json.dump(out, open(argv[1], "w"), indent=1)
    lo, hi = out["accuracy_all_ci95"]
    print(f"all windows: {out['accuracy_all']:.2%} (95% CI {lo:.2%}-{hi:.2%}), n={out['windows']}")
    for k, p, (a, b), c in out["lowest_precision"]:
        print(f"  precision {k:14s} {p:.1%} ({a:.1%}-{b:.1%}) of {c} calls")


if __name__ == "__main__":
    main()
