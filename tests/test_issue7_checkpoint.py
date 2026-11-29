"""Issue #7: checkpoints load with weights_only=True, carry their class list, and are hashed."""
import os
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from sigint import model as M  # noqa: E402
from sigint.synth import CLASSES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIPPED = os.path.join(ROOT, "data", "resnet18_modes_b15_10.pt")


def test_new_format_roundtrip_and_class_order(tmp_path):
    m = M.build_model(3, 3)
    classes = ["rtty", "ft8", "cw"]   # deliberately not synth.CLASSES order
    with torch.no_grad():
        m.fc.bias[:] = torch.tensor([0.0, 0.0, 10.0])
        m.fc.weight.zero_()
    path = str(tmp_path / "m.pt")
    M.save_checkpoint(m, path, classes, 3)
    clf = M.Classifier(path)
    assert clf.classes == classes and clf.meta["source"] == "checkpoint"
    label, p, _ = clf.predict(np.zeros((3, 128, 352), np.float32))
    assert label == "cw"           # row 2 of THIS file, not synth.CLASSES[2] ("rtty")


def test_pickled_object_is_refused(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    path = str(tmp_path / "evil.pt")
    torch.save({"x": Evil()}, path)
    with pytest.raises(pickle.UnpicklingError):
        M.load_checkpoint(path)


def test_metadata_must_match_weights(tmp_path):
    m = M.build_model(3, 3)
    path = str(tmp_path / "bad.pt")
    torch.save(dict(format=M.FORMAT, state_dict=m.state_dict(), classes=["cw", "ft8"], in_ch=3,
                    features_version="mc3-v1"), path)
    with pytest.raises(ValueError, match="metadata"):
        M.load_checkpoint(path)
    torch.save(dict(format=M.FORMAT, state_dict=m.state_dict(), classes=["cw", "ft8", "rtty"],
                    in_ch=3, features_version="mc3-v0"), path)
    with pytest.raises(ValueError, match="features"):
        M.load_checkpoint(path)


def test_legacy_without_sidecar_warns(tmp_path):
    path = str(tmp_path / "old.pt")
    torch.save(M.build_model(6, 1).state_dict(), path)
    with pytest.warns(UserWarning, match="no class list"):
        clf = M.Classifier(path)
    assert clf.classes == CLASSES[:6]


def test_sha256_mismatch_is_refused(tmp_path):
    path = str(tmp_path / "m.pt")
    M.save_checkpoint(M.build_model(2, 1), path, ["cw", "ft8"], 1)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("0" * 64 + "  m.pt\n")
    with pytest.raises(ValueError, match="SHA-256"):
        M.check_sha256(path, str(sums))
    sums.write_text(M.sha256(path) + "  m.pt\n")
    assert M.check_sha256(path, str(sums)) is True
    assert M.check_sha256(str(tmp_path / "other.pt"), str(sums)) is None


@pytest.mark.skipif(not os.path.exists(SHIPPED), reason="shipped model not present")
def test_shipped_model_hash_and_sidecar():
    assert M.check_sha256(SHIPPED) is True
    clf = M.Classifier(SHIPPED)
    assert clf.meta["source"] == "sidecar" and clf.classes == CLASSES[:76] and clf.in_ch == 3


def test_resume_state_is_weights_only_loadable(tmp_path):
    kind, key, pos, has_g, g = np.random.get_state()
    path = str(tmp_path / "ck.pt")
    torch.save(dict(rng=torch.get_rng_state(), np_rng=[kind, key.tolist(), int(pos), int(has_g),
                                                        float(g)], epoch=1, hist=[{"a": 1.0}]), path)
    ck = torch.load(path, weights_only=True)
    np.random.set_state((ck["np_rng"][0], np.array(ck["np_rng"][1], np.uint32), *ck["np_rng"][2:]))
