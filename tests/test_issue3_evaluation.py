"""Issue #3: all-window/per-class report with Wilson intervals; frozen off-air benchmark."""
import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stress"))
import eval_report  # noqa: E402
import offair_eval  # noqa: E402


def test_wilson_known_values():
    lo, hi = eval_report.wilson(0, 112)
    assert lo == pytest.approx(0, abs=1e-12) and hi == pytest.approx(0.0332, abs=1e-4)
    lo, hi = eval_report.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    assert eval_report.wilson(0, 0) == (None, None)


def test_report_precision_and_recall():
    res = {"confusion": {"labels": ["a", "b", "unknown"],
                         "matrix": [[8, 1, 1], [4, 6, 0]]}}
    out = eval_report.report(res)
    assert out["windows"] == 20 and out["accuracy_all"] == pytest.approx(0.7)
    assert out["unknown_all"] == 1
    assert out["per_class"]["a"]["precision"] == pytest.approx(8 / 12)
    assert out["per_class"]["b"]["recall"] == pytest.approx(0.6)
    assert out["lowest_precision"][0][0] == "a"


def test_shipped_report_matches_results():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = json.load(open(os.path.join(root, "results/classifier_b15_10_seed5.json")))
    out = eval_report.report(res)
    assert out["accuracy_all"] == pytest.approx(res["accuracy"])


def _set(tmp_path):
    t = np.arange(12000 * 40) / 12000
    sf.write(tmp_path / "a.wav", (0.1 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), 12000)
    (tmp_path / "manifest.csv").write_text(
        "file,start_s,end_s,label,dial_hz,rig_mode,source,notes\n"
        "a.wav,0,35,cw,7030000,CW,test,\n"
        "a.wav,5,40,other,,,test,\n")
    return str(tmp_path)


def test_manifest_and_windows(tmp_path):
    d = _set(tmp_path)
    rows = offair_eval.load_manifest(d)
    w = list(offair_eval.windows(d, rows))
    # 35 s stretch: windows at 0 and 15, plus one aligned to the end (20); same for 5..40
    assert [t for _, t, _ in w] == [0.0, 15.0, 20.0, 5.0, 20.0, 25.0]
    assert all(len(x) == 180000 for _, _, x in w)


def test_manifest_rejects_short_stretch(tmp_path):
    (tmp_path / "manifest.csv").write_text("file,start_s,end_s,label\na.wav,0,10,cw\n")
    with pytest.raises(SystemExit):
        offair_eval.load_manifest(str(tmp_path))


def test_frozen_set_refuses_changes(tmp_path):
    d = _set(tmp_path)
    rows = offair_eval.load_manifest(d)
    assert offair_eval.check_frozen(d, offair_eval.fingerprint(d, rows)) == "frozen now"
    assert offair_eval.check_frozen(d, offair_eval.fingerprint(d, rows)) == "unchanged"
    with open(tmp_path / "manifest.csv", "a") as f:
        f.write("a.wav,0,20,cw,,,test,\n")
    with pytest.raises(SystemExit, match="changed since it was frozen"):
        offair_eval.check_frozen(d, offair_eval.fingerprint(d, offair_eval.load_manifest(d)))


def test_score_counts_other_as_unknown():
    out = offair_eval.score([("cw", "cw"), ("unknown", "unknown"), ("cw", "rtty")], ["cw", "rtty"])
    assert out["accuracy"] == pytest.approx(2 / 3)
    assert out["per_class"]["rtty"]["precision"] == 0
