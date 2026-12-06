"""Self-contained local inference for the compressed own-ensemble checkpoint."""

from pathlib import Path

import torch

from minimol.models.activation_lowrank import LowRankAffine, MeanOnlyReadout, eligible, replace
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout


def load_lowrank(path, expected_sha256, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    path = Path(path)
    if not expected_sha256 or sha256_file(path) != expected_sha256:
        raise ValueError("checkpoint SHA256 mismatch before deserialization")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    metadata = blob["metadata"]
    if (
        metadata.get("model_family") != "own_ensemble_activation_lowrank_v1"
        or metadata.get("test_labels_used") is not False
    ):
        raise ValueError("unsupported local research checkpoint")
    state = blob["model_state"]
    flanks = _checkpoint_flanks({key: state["construct." + key] for key in ["left", "right"]})
    model = OwnRegEnsemble(
        ConstructRegV2(flanks=flanks), MeanOnlyReadout(ResidualReadout(ExpandedReg(), "summary"))
    )
    allowed = eligible(model)
    seen = set()
    for spec in blob["specs"]:
        name = spec["name"]
        if name in seen or name not in allowed:
            raise ValueError("duplicate or unsupported factorized layer")
        seen.add(name)
        original = allowed[name]
        out, incoming = original.weight.shape[:2]
        pointwise = original.weight.ndim == 3
        rank = spec["rank"]
        if (
            spec["incoming"] != incoming
            or spec["outgoing"] != out
            or spec["pointwise"] != pointwise
            or not isinstance(rank, int)
            or not 1 <= rank <= min(incoming, out)
        ):
            raise ValueError("factorized layer specification mismatch")
        replace(model, name, LowRankAffine(incoming, out, rank, pointwise))
    model.load_state_dict(state, strict=True)
    count = sum(p.numel() for p in model.parameters())
    if count != metadata["parameters"] or count > 2_053_591:
        raise ValueError("deployment parameter count mismatch or cap exceeded")
    model.parameter_count = count
    return model.to(device).eval(), metadata
