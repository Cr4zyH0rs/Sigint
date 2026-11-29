"""Issue #10: bounded class lists per dataset mode, an explicit fldigi split, and validation
takes that training never sees."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "stress"))
import make_dataset as md  # noqa: E402
from sigint import synth, synth_fldigi  # noqa: E402


def test_modes_are_bounded_and_cover_every_class_once():
    batches = ["mc", "mc6", "mc7", "mc8", "mc9", "mc10", "mc11", "mc14", "mc15"]
    seen = [c for b in batches for c in md.MODES[b][0]]
    assert seen == synth.CLASSES              # each class in exactly one incremental batch
    assert md.MODES["full"][0] == synth.CLASSES
    assert md.MODES["batch5"][0] == synth.CLASSES[26:33]   # was the open-ended CLASSES[26:]
    assert md.MODES["batch2"][0] == synth.CLASSES[6:13]    # was CLASSES[6:]


def test_split_must_be_set(monkeypatch):
    monkeypatch.delenv("SIGINT_FLDIGI_SPLIT", raising=False)
    with pytest.raises(RuntimeError, match="SIGINT_FLDIGI_SPLIT"):
        synth_fldigi.generate("olivia", np.random.default_rng(0), 0.0)


def test_bad_split_name():
    with pytest.raises(ValueError):
        synth_fldigi.split_files("training", "olivia")


def _fake_takes(tmp_path, monkeypatch, n_train=7, n_test=2):
    for folder, n in (("train", n_train), ("test", n_test)):
        d = tmp_path / folder
        d.mkdir(exist_ok=True)
        for k in range(n):
            (d / f"olivia__OLIVIA-8_250__{folder}{k}.wav").write_bytes(f"{folder}{k}".encode())
    monkeypatch.setattr(synth_fldigi, "ROOT", str(tmp_path))


def test_val_is_held_out_from_train(tmp_path, monkeypatch):
    _fake_takes(tmp_path, monkeypatch)
    tr = synth_fldigi.split_files("train", "olivia")
    va = synth_fldigi.split_files("val", "olivia")
    te = synth_fldigi.split_files("test", "olivia")
    assert va and tr and te
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert len(tr) + len(va) == 7
    counts = synth_fldigi.check_splits(["olivia"])
    assert counts[("olivia", "val")] == 1


def test_duplicate_audio_across_splits_refused(tmp_path, monkeypatch):
    _fake_takes(tmp_path, monkeypatch)
    (tmp_path / "test" / "olivia__OLIVIA-8_250__dup.wav").write_bytes(b"train0")
    with pytest.raises(ValueError, match="same audio"):
        synth_fldigi.check_splits(["olivia"])


def test_empty_split_refused(tmp_path, monkeypatch):
    _fake_takes(tmp_path, monkeypatch, n_test=0)
    with pytest.raises(FileNotFoundError):
        synth_fldigi.check_splits(["olivia"])
