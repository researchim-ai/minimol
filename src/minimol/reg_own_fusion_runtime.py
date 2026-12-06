"""Self-contained own-fusion checkpoint loading, no teacher artifacts needed."""

import torch

from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_own_fusion import OwnFusionReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout


def load_own_fusion(path, expected_sha256, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    if sha256_file(path) != expected_sha256:
        raise ValueError("own-fusion checkpoint SHA256 mismatch before deserialization")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    meta, state = blob["metadata"], blob["model_state"]
    if (
        meta.get("model_family") != "own_cross_fusion_v1"
        or meta.get("published_malinois_component") is not False
        or meta.get("test_labels_used") is not False
    ):
        raise ValueError("own-only research checkpoint required")
    flanks = _checkpoint_flanks({k: state["base.construct." + k] for k in ["left", "right"]})
    base = OwnRegEnsemble(ConstructRegV2(flanks=flanks), ResidualReadout(ExpandedReg(), "summary"))
    model = OwnFusionReg(base, width=meta["width"], hidden=meta["hidden"])
    model.load_state_dict(state, strict=True)
    if model.parameter_count != meta["parameters"] or model.parameter_count > 4107183:
        raise ValueError("own model parameter count mismatch or cap exceeded")
    return model.to(device).eval(), meta
