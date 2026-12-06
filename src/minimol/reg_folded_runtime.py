"""Self-contained mean inference for folded-construct lowrank research checkpoints."""

import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine, MeanOnlyReadout, eligible, replace
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.lowrank_bn_fold import fold_construct
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout


def load_folded(path, expected_sha256, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    if sha256_file(path) != expected_sha256:
        raise ValueError("checkpoint SHA256 mismatch before deserialization")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state, meta = blob["model_state"], blob["metadata"]
    if (
        meta.get("model_family") != "own_ensemble_folded_mean_v1"
        or meta.get("test_labels_used") is not False
    ):
        raise ValueError("folded mean-only research checkpoint required")
    model = OwnRegEnsemble(
        ConstructRegV2(
            flanks=_checkpoint_flanks({k: state["construct." + k] for k in ["left", "right"]})
        ),
        MeanOnlyReadout(ResidualReadout(ExpandedReg(), "summary")),
    )
    model.expanded.primary.scale_head = nn.Identity()
    allowed, seen = eligible(model), set()
    for spec in blob["specs"]:
        name = spec["name"]
        if name in seen or name not in allowed:
            raise ValueError("duplicate or unsupported factorized layer")
        seen.add(name)
        layer = allowed[name]
        out, incoming = layer.weight.shape[:2]
        if (
            spec["incoming"] != incoming
            or spec["outgoing"] != out
            or spec["pointwise"] != (layer.weight.ndim == 3)
            or not isinstance(spec["rank"], int)
            or not 1 <= spec["rank"] <= min(incoming, out)
        ):
            raise ValueError("factorized shape mismatch")
        replace(model, name, LowRankAffine(incoming, out, spec["rank"], spec["pointwise"]))
    model, plan = fold_construct(model.eval())
    if plan != blob["folds"]:
        raise ValueError("folded module plan differs from checkpoint")
    model.load_state_dict(state, strict=True)
    model.parameter_count = sum(p.numel() for p in model.parameters())
    if model.parameter_count != meta["parameters"] or model.parameter_count > 2_053_591:
        raise ValueError("deployment parameter count mismatch or cap exceeded")
    return model.to(device).eval(), meta
