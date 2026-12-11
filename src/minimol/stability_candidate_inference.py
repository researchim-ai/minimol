"""Locked CPU inference for research-only additive and Ridge-residual candidates."""

import argparse
import json
from pathlib import Path

import numpy as np

from minimol.agent_rna import sha
from minimol.carbon_lab import write

CONFIG = Path("configs/research/stability_candidates_v1.json")


def checked_run(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if not {"report.json", "completion.json", "ridge.npz"} <= set(manifest["files"]):
        raise ValueError("incomplete candidate manifest")
    for name, digest in manifest["files"].items():
        p = root / name
        if Path(name).name != name or p.is_symlink() or sha(p) != digest:
            raise ValueError("frozen candidate payload changed")
    report = json.loads((root / "report.json").read_text())
    if report["schema"] != "minimol_stability_candidates_v1" or report["test_assessed"]:
        raise ValueError("unassessed research candidates required")
    return root, report


def seal(root):
    root, report = checked_run(root)
    if sha(CONFIG) != report["protocol_sha256"]:
        raise ValueError("executed candidate protocol changed")
    c = json.loads(CONFIG.read_text())
    runtime = [
        "src/minimol/stability_candidates.py",
        "src/minimol/fluoro_model.py",
        "src/minimol/fluoro_projection.py",
        "src/minimol/lab_runtime.py",
    ]
    for path in runtime:
        if sha(path) != c["pins"][path]:
            raise ValueError("executed runtime changed")
    if (root / "inference.json").exists():
        raise FileExistsError("candidate inference lock already exists")
    write(
        root / "inference.json",
        dict(
            schema="minimol_stability_candidate_inference_v1",
            manifest_sha256=sha(root / "manifest.json"),
            inference_runtime_sha256=sha(__file__),
            runtime_sha256={p: sha(p) for p in runtime},
            seeds=c["seeds"],
            reference_length_range=[37, 72],
            max_substitutions=2,
            output_units="ProteinGym processed ddG_ML_float score; higher means more stable",
            source_notice=c["source_notice"],
            weights_license="Apache-2.0",
            research_only=True,
        ),
    )


def predict(root, records, profile="additive-mean"):
    import torch

    from minimol.fluoro_model import feature
    from minimol.fluoro_projection import physical
    from minimol.lab_runtime import numeric_predict
    from minimol.stability_candidates import additive_network, residual_network, site_features

    root = Path(root)
    lock = json.loads((root / "inference.json").read_text())
    if (
        lock["schema"] != "minimol_stability_candidate_inference_v1"
        or lock["inference_runtime_sha256"] != sha(__file__)
        or lock["manifest_sha256"] != sha(root / "manifest.json")
    ):
        raise ValueError("candidate inference lock changed")
    for path, digest in lock["runtime_sha256"].items():
        if sha(path) != digest:
            raise ValueError("frozen candidate runtime changed")
    root, report = checked_run(root)
    profiles = {f"{arm}-{kind}" for arm in ["additive", "residual"] for kind in ["mean", "seed11"]}
    if profile not in profiles:
        raise ValueError("explicit additive/residual mean/seed11 profile required")
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 explicit id/reference/variant records required")
    site, masks, dense = [], [], []
    arm, kind = profile.split("-")
    for row in records:
        if not isinstance(row, dict) or set(row) != {"id", "reference", "variant"}:
            raise ValueError("id/reference/variant required")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("nonempty string id required")
        ref, var = row["reference"], row["variant"]
        if not isinstance(ref, str) or not 37 <= len(ref) <= 72:
            raise ValueError("pilot reference length37..72AA required")
        s, m = site_features(ref, var)
        site.append(s)
        masks.append(m)
        if arm == "residual":
            dense.append(feature(ref, var))
    site = torch.from_numpy(np.stack(site))
    mask = torch.from_numpy(np.stack(masks))
    base = np.zeros(len(records), np.float32)
    if arm == "residual":
        x = physical(np.stack(dense))
        with np.load(root / "ridge.npz", allow_pickle=False) as arrays:
            base = numeric_predict(arrays, x, "linear", False).astype(np.float32)
        x = torch.from_numpy(x)
    seeds = lock["seeds"] if kind == "mean" else [11]
    torch.set_num_threads(2)
    results = []
    for seed in seeds:
        net = (additive_network() if arm == "additive" else residual_network()).eval()
        net.load_state_dict(
            torch.load(root / f"{arm}_seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        with torch.inference_mode():
            values = net(site, mask) if arm == "additive" else net(x).squeeze(-1)
        results.append(values.numpy() * report["train_scales"][arm] + base)
    values = np.stack(results)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite candidate output")
    neural = report["neural_parameters"][arm] * len(seeds)
    linear = report["linear_parameters"] if arm == "residual" else 0
    return [
        dict(
            id=row["id"],
            profile=profile,
            stability_score=float(values[:, i].mean()),
            seed_disagreement=float(values[:, i].std()) if len(seeds) > 1 else None,
            disagreement_is_calibrated_uncertainty=False,
            units=lock["output_units"],
            evaluated_parameters=neural + linear,
            neural_parameters=neural,
            linear_parameters=linear,
            research_only=True,
            test_assessed=False,
            applicability="37..72AA domain, at most2substitutions; cross-family accuracy unestablished",
        )
        for i, row in enumerate(records)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seal", "predict"])
    parser.add_argument("root")
    parser.add_argument("--input")
    parser.add_argument("--out")
    parser.add_argument("--profile", default="additive-mean")
    args = parser.parse_args()
    if args.action == "seal":
        seal(args.root)
    else:
        if not args.input or not args.out:
            parser.error("--input and --out required")
        if Path(args.out).exists():
            raise FileExistsError(args.out)
        write(args.out, predict(args.root, json.loads(Path(args.input).read_text()), args.profile))


if __name__ == "__main__":
    main()
