"""Mode classifier: torchvision ResNet-18 with a 1-channel stem.

torchvision.models.resnet18 (He et al., "Deep Residual Learning for Image
Recognition", CVPR 2016; https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
Trained from scratch here because the pretrained-weight download host is not
reachable from this test environment.

Checkpoint loading (issue #7)
- Always `torch.load(..., weights_only=True)`: only tensors and plain containers are
  unpickled, never arbitrary objects (https://pytorch.org/docs/stable/generated/torch.load.html;
  the default became True in torch 2.6, so it is passed explicitly for older versions).
- The ordered class list, input channels and feature version travel with the model, either
  inside the checkpoint (format "sigint-ckpt-1", written by stress/train.py) or, for older plain
  state_dict files, in a sidecar `<model>.json`. predict() names classes from that list, so an
  insert or reorder in synth.CLASSES can no longer silently relabel an old model.
- If data/SHA256SUMS lists the file, its SHA-256 must match before loading.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torchvision

from .synth import CLASSES

log = logging.getLogger("sigint")
FORMAT = "sigint-ckpt-1"
SUMS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "SHA256SUMS")


def build_model(n_classes: int = len(CLASSES), in_ch: int = 1) -> nn.Module:
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return m


def features_version(in_ch: int) -> str:
    from . import features
    return features.FEATURES_VERSION_MC if in_ch == 3 else features.FEATURES_VERSION_1CH


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_sha256(path: str, sums: str = SUMS) -> bool | None:
    """True if `sums` lists the file and the hash matches, None if it is not listed.
    Raises ValueError on a mismatch. `sums` uses the sha256sum(1) format."""
    if not os.path.exists(sums):
        return None
    name = os.path.basename(path)
    with open(sums) as f:
        want = {ln.split()[1].lstrip("*").split("/")[-1]: ln.split()[0]
                for ln in f if ln.strip() and not ln.startswith("#")}
    if name not in want:
        return None
    got = sha256(path)
    if got != want[name]:
        raise ValueError(f"{path}: SHA-256 {got} does not match {sums} ({want[name]})")
    return True


def save_checkpoint(model: nn.Module, path: str, classes, in_ch: int, extra: dict | None = None):
    """Write a weights-only-loadable checkpoint that carries its own class list."""
    if len(classes) != model.fc.out_features:
        raise ValueError(f"{len(classes)} class names for {model.fc.out_features} outputs")
    torch.save(dict(format=FORMAT, state_dict=model.state_dict(), classes=list(classes),
                    in_ch=int(in_ch), features_version=features_version(in_ch),
                    **(extra or {})), path)


def load_checkpoint(path: str, device="cpu"):
    """Return (state_dict, meta) where meta has classes, in_ch, features_version, source."""
    check_sha256(path)
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and obj.get("format") == FORMAT:
        sd = obj["state_dict"]
        meta = dict(classes=list(obj["classes"]), in_ch=int(obj["in_ch"]),
                    features_version=obj["features_version"], source="checkpoint")
    else:  # older plain state_dict
        sd = obj
        n, in_ch = sd["fc.weight"].shape[0], sd["conv1.weight"].shape[1]
        side = os.path.splitext(path)[0] + ".json"
        if os.path.exists(side):
            with open(side) as f:
                m = json.load(f)
            meta = dict(classes=list(m["classes"]), in_ch=int(m["in_ch"]),
                        features_version=m["features_version"], source="sidecar")
        else:
            warnings.warn(f"{path} carries no class list and has no sidecar {side}; assuming "
                          f"the first {n} entries of synth.CLASSES", stacklevel=2)
            meta = dict(classes=CLASSES[:n], in_ch=int(in_ch),
                        features_version=features_version(in_ch), source="assumed")
    n, in_ch = sd["fc.weight"].shape[0], sd["conv1.weight"].shape[1]
    if len(meta["classes"]) != n or meta["in_ch"] != in_ch:
        raise ValueError(f"{path}: metadata says {len(meta['classes'])} classes / {meta['in_ch']} "
                         f"channels, weights have {n} / {in_ch}")
    if meta["features_version"] != features_version(in_ch):
        raise ValueError(f"{path}: trained on features {meta['features_version']}, this code makes "
                         f"{features_version(in_ch)}")
    unknown = [c for c in meta["classes"] if c not in CLASSES]
    if unknown:
        raise ValueError(f"{path}: classes not in synth.CLASSES: {unknown}")
    return sd, meta


class Classifier:
    def __init__(self, path: str | None = None, device="cpu"):
        self.device = device
        if path:
            state, meta = load_checkpoint(path, device)
        else:
            state, meta = None, dict(classes=list(CLASSES), in_ch=1,
                                     features_version=features_version(1), source="new")
        self.classes = meta["classes"]
        self.meta = meta
        # 1 input channel = features.spectrogram; 3 = features.spectrogram_mc
        self.in_ch = meta["in_ch"]
        self.model = build_model(len(self.classes), self.in_ch).to(device)
        if state:
            self.model.load_state_dict(state)
        self.model.eval()

    def featurize(self, x12k: np.ndarray) -> np.ndarray:
        from . import features
        return features.spectrogram_mc(x12k) if self.in_ch == 3 else features.spectrogram(x12k)

    @torch.no_grad()
    def predict(self, spec: np.ndarray):
        t = torch.from_numpy(np.asarray(spec, np.float32))
        t = (t[None, None] if t.ndim == 2 else t[None]).to(self.device)
        p = torch.softmax(self.model(t), 1)[0].cpu().numpy()
        i = int(p.argmax())
        return self.classes[i], float(p[i]), p
