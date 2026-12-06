"""Own independently trained encoder, loaded from one verified checkpoint."""

import torch

from minimol.models.reg_construct_window import WindowConstructReg as ConstructRegV2
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.tracking import sha256_file


def load_independent(path, expected_sha256, device="cpu"):
    if str(device) not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 required")
    if sha256_file(path) != expected_sha256:
        raise ValueError("independent checkpoint SHA256 mismatch")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state, meta = blob["model_state"], blob["metadata"]
    if (
        meta.get("model_family") != "own_size_control_v1"
        or meta.get("learned_weights_copied") is not False
        or meta.get("foreign_teacher_targets_used") is not False
        or meta.get("clean_from_scratch") is not True
        or meta.get("test_labels_used") is not False
        or meta.get("foreign_model_loaded") is not False
        or meta.get("full_training_completed") is not True
        or meta.get("recipe") != "construct_4m"
        or meta.get("window_bp") != 600
    ):
        raise ValueError("completed fresh own encoder required")
    model = ConstructRegV2(
        "construct_4m", flanks=_checkpoint_flanks(state), window_bp=meta["window_bp"]
    )
    model.load_state_dict(state, strict=True)
    if model.parameter_count != 3602819 or model.parameter_count != meta["parameters"]:
        raise ValueError("independent encoder parameter count mismatch")
    return model.to(device).eval(), meta
