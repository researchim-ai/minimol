"""Single-file own-standard inference without source or published checkpoints."""

import torch

from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout


def load_own_standard(path, expected_sha256, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    if sha256_file(path) != expected_sha256:
        raise ValueError("own standard checkpoint SHA256 mismatch")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state, meta = blob["model_state"], blob["metadata"]
    if (
        meta.get("model_family") != "own_standard_selfcontained_v1"
        or meta.get("published_malinois_component") is not False
        or meta.get("test_labels_used") is not False
    ):
        raise ValueError("self-contained own standard checkpoint required")
    flanks = _checkpoint_flanks({k: state["construct." + k] for k in ["left", "right"]})
    model = OwnRegEnsemble(ConstructRegV2(flanks=flanks), ResidualReadout(ExpandedReg(), "summary"))
    model.load_state_dict(state, strict=True)
    if model.parameter_count != 3703733 or model.parameter_count != meta["parameters"]:
        raise ValueError("own standard parameter count mismatch")
    return model.to(device).eval(), meta
