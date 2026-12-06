"""Load the complete own joint model without source or foreign checkpoints."""

import torch

from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_own_joint import OwnJointReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout


def load_own_joint(path, expected_sha256, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    if sha256_file(path) != expected_sha256:
        raise ValueError("own joint SHA256 mismatch")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state, meta = blob["model_state"], blob["metadata"]
    if (
        meta.get("model_family") != "own_joint_cross_v1"
        or meta.get("published_malinois_component") is not False
        or meta.get("foreign_teacher_in_this_run") is not False
        or meta.get("test_labels_used") is not False
    ):
        raise ValueError("own supervised research model required")
    flanks = _checkpoint_flanks({k: state["base.construct." + k] for k in ["left", "right"]})
    base = OwnRegEnsemble(ConstructRegV2(flanks=flanks), ResidualReadout(ExpandedReg(), "summary"))
    model = OwnJointReg(base, meta["width"], meta["hidden"])
    model.load_state_dict(state, strict=True)
    if model.parameter_count != meta["parameters"] or model.parameter_count > 4107183:
        raise ValueError("own joint parameter cap mismatch")
    return model.to(device).eval(), meta
