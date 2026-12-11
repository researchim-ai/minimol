"""Local, integrity-checked inference for the measured stability development pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from minimol.agent_rna import sha
from minimol.carbon_lab import write


def checked_run(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        path = root / name
        if Path(name).name != name or path.is_symlink() or sha(path) != digest:
            raise ValueError("frozen stability run payload changed")
    report = json.loads((root / "report.json").read_text())
    if report["schema"] != "minimol_stability_development_v1" or report["test_assessed"]:
        raise ValueError("unassessed development pilot required")
    return root, report


def seal(root):
    root, report = checked_run(root)
    protocol = Path("configs/research/protein_stability_v1.json")
    if sha(protocol) != report["protocol_sha256"]:
        raise ValueError("executed protocol changed")
    c = json.loads(protocol.read_text())
    runtime = ["src/minimol/fluoro_model.py", "src/minimol/fluoro_projection.py"]
    for path in runtime:
        if sha(path) != c["pins"][path]:
            raise ValueError("executed feature/network runtime changed")
    lock = root / "inference.json"
    if lock.exists():
        raise FileExistsError("inference lock already exists")
    write(
        lock,
        dict(
            schema="minimol_stability_inference_v1",
            manifest_sha256=sha(root / "manifest.json"),
            runtime_sha256={path: sha(path) for path in runtime},
            inference_runtime_sha256=sha(__file__),
            seeds=c["seeds"],
            source_notice="LICENSES/Protein_Stability_v1.md",
            weights_license="Apache-2.0",
            output_units=report["output_units"],
            research_only=True,
        ),
    )


def predict(root, records, profile="mean"):
    import torch

    from minimol.fluoro_model import feature, network
    from minimol.fluoro_projection import physical

    root = Path(root)
    lock = json.loads((root / "inference.json").read_text())
    if (
        lock["schema"] != "minimol_stability_inference_v1"
        or lock["inference_runtime_sha256"] != sha(__file__)
        or lock["manifest_sha256"] != sha(root / "manifest.json")
    ):
        raise ValueError("stability inference lock changed")
    for path, digest in lock["runtime_sha256"].items():
        if sha(path) != digest:
            raise ValueError("frozen stability runtime changed")
    root, report = checked_run(root)
    if profile not in {"mean", "seed11"}:
        raise ValueError("fixed mean or preregistered seed11 profile required")
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 explicit reference/variant records required")
    for row in records:
        if not isinstance(row, dict) or set(row) != {"id", "reference", "variant"}:
            raise ValueError("id/reference/variant required")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("nonempty string id required")
    x = physical(np.stack([feature(r["reference"], r["variant"]) for r in records]))
    torch.set_num_threads(2)
    predictions = []
    seeds = lock["seeds"] if profile == "mean" else [11]
    for seed in seeds:
        net = network().eval()
        net.load_state_dict(
            torch.load(root / f"mlp_seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        with torch.inference_mode():
            values = net(torch.from_numpy(x)).squeeze(-1).numpy()
        predictions.append(values * report["target_scale"] + report["target_mean"])
    values = np.stack(predictions)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite model output")
    return [
        dict(
            id=row["id"],
            stability_score=float(values[:, i].mean()),
            seed_disagreement=float(values[:, i].std()) if len(seeds) > 1 else None,
            disagreement_is_calibrated_uncertainty=False,
            units=lock["output_units"],
            parameters=report["parameters_single"] * len(seeds),
            research_only=True,
            applicability="Short-domain substitution pilot; arbitrary-protein accuracy not established",
        )
        for i, row in enumerate(records)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seal", "predict"])
    parser.add_argument("root")
    parser.add_argument("--input")
    parser.add_argument("--out")
    parser.add_argument("--profile", default="mean", choices=["mean", "seed11"])
    args = parser.parse_args()
    if args.action == "seal":
        seal(args.root)
    else:
        if not args.input or not args.out:
            parser.error("--input and --out are required for predict")
        if Path(args.out).exists():
            raise FileExistsError(args.out)
        write(args.out, predict(args.root, json.loads(Path(args.input).read_text()), args.profile))


if __name__ == "__main__":
    main()
