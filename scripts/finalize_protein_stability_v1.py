"""Recover completed v1 payload after exclusive status-file write failure; NO fitting.

Original runner and logs are preserved. Completion is an additional file, not a
rewrite of the original RUNNING event. Validate complete predictions and weights
before sealing the run; independent numerical replay is a subsequent check.
"""

import json
from pathlib import Path

import numpy as np
import torch

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import network


def run():
    config = Path("configs/research/protein_stability_v1.json")
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("original executed code/source changed")
    root = Path(c["out"]).parent / "run"
    report = json.loads((root / "report.json").read_text())
    if report["protocol_sha256"] != sha(config):
        raise ValueError("original protocol mismatch")
    expected = {f"mlp_seed{seed}" for seed in c["seeds"]} | {
        "mlp_mean",
        "ridge",
        "extra_trees",
        "train_mean",
    }
    if set(report["reports"]) != expected:
        raise ValueError("incomplete methods")
    with np.load(root / "validation_predictions.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != expected or not all(np.isfinite(arrays[k]).all() for k in expected):
            raise ValueError("incomplete predictions")
    for seed in c["seeds"]:
        net = network()
        net.load_state_dict(
            torch.load(root / f"mlp_seed{seed}.pt", map_location="cpu", weights_only=True)
        )
    for name in ["ridge", "extra_trees"]:
        with np.load(root / f"{name}.npz", allow_pickle=False) as arrays:
            if not arrays.files:
                raise ValueError("empty control payload")
    write(
        root / "completion.json",
        dict(
            status="COMPLETED_DEVELOPMENT_ONLY",
            fitting_repeated=False,
            recovered_from="Exclusive status.json write failed after all fits and report persisted",
            initial_status_preserved=True,
            finalizer_sha256=sha(__file__),
        ),
    )
    write(
        root / "manifest.json",
        dict(
            protocol_sha256=sha(config),
            prepared_sha256=report["prepared_sha256"],
            files={p.name: sha(p) for p in root.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    run()
