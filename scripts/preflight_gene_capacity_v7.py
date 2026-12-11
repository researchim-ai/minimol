"""Verify same-device initial predictions for compact and expanded models before fitting."""

import json
from pathlib import Path

import numpy as np
import torch
from train_gene_warmup_v1 import predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_capacity_model import GeneCapacity
from minimol.gene_context_model import GeneContext


def run():
    parent = Path("artifacts/gene_diagnosis_v6/bce")
    r = json.loads((parent / "report.json").read_text())
    if sha(parent / "best.pt") != r["best_sha256"]:
        raise ValueError("frozen parent changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise ValueError("4GiB free host GPU required")
    out = Path("artifacts/gene_basidio_v7/initial_predictions")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(109)
    torch.backends.cuda.matmul.allow_tf32 = True
    state = torch.load(parent / "best.pt", map_location="cpu", weights_only=True)
    compact, expanded = GeneContext().cuda().eval(), GeneCapacity().cuda().eval()
    compact.load_state_dict(state)
    expanded.load_compact(state)
    errors = {}
    for genus, path in [
        ("coccidioides", "artifacts/gene_warmup_v1/data"),
        ("mycena", "artifacts/mycena_development_v1/data"),
    ]:
        path = Path(path)
        c, y = [
            np.load(path / f"validation_{name}.npy", mmap_mode="r") for name in ["codes", "labels"]
        ]
        offsets = json.loads((path / "validation_offsets.json").read_text())
        a, b = predict(compact, c, y, offsets), predict(expanded, c, y, offsets)
        error = float(np.max(np.abs(a - b)))
        if error > 1e-6:
            raise ValueError("function-preserving initialization failed on actual GPU path")
        np.savez_compressed(out / f"compact_{genus}.npz", probabilities=a)
        np.savez_compressed(out / f"expanded_{genus}.npz", probabilities=b)
        prior = np.load(parent / f"best_{genus}.npz")["probabilities"]
        errors[genus] = dict(
            compact_expanded_max_abs_error=error,
            prior_gpu_cache_max_abs_error=float(np.abs(a - prior).max()),
        )
    write(
        out / "report.json",
        dict(
            status="PASS_SAME_DEVICE_FUNCTION_PRESERVING_INITIALIZATION",
            parent_sha256=r["best_sha256"],
            compact_parameters=sum(p.numel() for p in compact.parameters()),
            expanded_parameters=sum(p.numel() for p in expanded.parameters()),
            errors=errors,
            device=torch.cuda.get_device_name(),
            fits=0,
            independent_test=False,
            runner_sha256=sha(__file__),
            files={f.name: sha(f) for f in out.iterdir() if f.is_file()},
        ),
    )


if __name__ == "__main__":
    run()
