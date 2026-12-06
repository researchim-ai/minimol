"""Standalone compact research checkpoint: original ensemble weights not required."""

import json
from pathlib import Path

import torch

from minimol.models.construct_prefix import ConstructPrefixReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.reg_gated import GatedReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file


def load_prefix(manifest_path, device="cpu"):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != "minimol_reg_prefix_research_v1" or set(manifest["components"]) != {
        "compact"
    }:
        raise ValueError("unsupported compact model manifest")
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("only CPU or GPU0 supported")
    info = manifest["components"]["compact"]
    path = (manifest_path.parent / info["path"]).resolve()
    if sha256_file(path) != info["sha256"]:
        raise ValueError("compact checkpoint SHA256 mismatch")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    metadata = blob["metadata"]
    if (
        metadata.get("test_labels_used") is not False
        or metadata.get("model_family") != "construct_donor_prefix"
    ):
        raise ValueError("verified train-only prefix checkpoint required")
    flanks = _checkpoint_flanks(
        {key: blob["model_state"]["base." + key] for key in ["left", "right"]}
    )
    # GatedReg supplies module shapes, not pretrained weights. All deployed
    # weights, including the donor prefix, come from the single pinned artifact.
    model = ConstructPrefixReg(ConstructRegV2(flanks=flanks), GatedReg().encoder)
    model.load_state_dict(blob["model_state"])
    if model.parameter_count != manifest["parameters"]:
        raise ValueError("compact deployment parameter count mismatch")
    return model.to(torch.device(device)).eval(), manifest
