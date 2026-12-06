"""Pinned local-use own-ensemble plus published Malinois point-prediction mixture."""

import json
from pathlib import Path

from torch import nn

from minimol.models.reg_published_malinois import PublishedMalinois
from minimol.models.specialist_adapters import SOURCE
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.tracking import sha256_file


class DualReg(nn.Module):
    def __init__(self, own, published):
        super().__init__()
        self.own = own
        self.published = published
        self.parameter_count = sum(p.numel() for p in self.parameters())

    def forward(self, x, pad_mask=None):
        return 0.5 * (self.own(x, pad_mask) + self.published(x, pad_mask))


def load_dual(path, expected_sha256=None, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    path = Path(path).resolve()
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("mixture manifest SHA256 mismatch")
    manifest = json.loads(path.read_text())
    if manifest["schema"] != "minimol_reg_dual_teacher_v1" or manifest["blend"] != [0.5, 0.5]:
        raise ValueError("fixed arithmetic mixture required")
    if manifest["parameters"] != 7810916 or manifest["forward_views"] != 5:
        raise ValueError("unexpected mixture accounting")
    for file, digest in manifest["implementation_hashes"].items():
        if sha256_file(file) != digest:
            raise ValueError("published implementation changed: " + file)
    own_info, published_info = manifest["components"]["own"], manifest["components"]["published"]
    own_path = (path.parent / own_info["manifest"]).resolve()
    published_path = (path.parent / published_info["checkpoint"]).resolve()
    if published_path != (SOURCE / "malinois_checkpoint.pt").resolve():
        raise ValueError("published adapter uses the pinned local checkpoint path")
    if (
        sha256_file(own_path) != own_info["sha256"]
        or sha256_file(published_path) != published_info["sha256"]
    ):
        raise ValueError("mixture component SHA256 mismatch before loading")
    own, _ = load_ensemble(own_path, device=device)
    published = PublishedMalinois()
    model = DualReg(own, published).to(device).eval()
    if model.parameter_count != manifest["parameters"]:
        raise ValueError("mixture parameter count mismatch")
    return model, manifest
