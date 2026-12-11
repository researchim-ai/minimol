"""Exploratory count-routed stability specialist; frozen single/double branches."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from minimol.agent_rna import sha
from minimol.carbon_lab import write

CONFIG = Path("configs/research/stability_router_v1.json")


def build():
    from minimol.protein_stability import metrics

    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen router hypothesis/source changed")
    source = Path(c["candidate_run"])
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    y = np.load(c["validation_targets"])
    a = np.load(c["validation_assays"])
    rows = json.loads(Path(c["validation_rows"]).read_text())
    count = np.array([r["mutation_count"] for r in rows])
    if not set(count) <= {1, 2} or len(count) != len(y):
        raise ValueError("single/double substitution development cohort required")
    with np.load(source / "validation_predictions.npz", allow_pickle=False) as z:
        values = np.where(count == 1, z["additive_mean"], z["ridge"])
        ridge = metrics(y, z["ridge"], a)
    measured = metrics(y, values, a)
    advances = (
        measured["macro_mae"] < ridge["macro_mae"]
        and measured["macro_spearman"] >= ridge["macro_spearman"] - 0.01
    )
    np.save(root / "validation_predictions.npy", values)
    write(
        root / "assessment.json",
        dict(
            schema="minimol_stability_router_development_v1",
            metrics=measured,
            ridge=ridge,
            development_gate_passed=bool(advances),
            exploratory_post_outcome_hypothesis=True,
            original_two_arm_gate_passed=False,
            test_assessed=False,
            release_promoted=False,
            new_training_fits=0,
            protocol_sha256=sha(CONFIG),
        ),
    )
    bundle = root / "bundle"
    bundle.mkdir()
    for seed in [11, 29, 47]:
        shutil.copyfile(source / f"additive_seed{seed}.pt", bundle / f"additive_seed{seed}.pt")
    shutil.copyfile(source / "ridge.npz", bundle / "ridge.npz")
    shutil.copyfile(c["source_notice"], bundle / "SOURCE_NOTICE.md")
    shutil.copyfile("LICENSE", bundle / "LICENSE-WEIGHTS")
    training = json.loads((source / "report.json").read_text())
    runtime = [
        __file__,
        "src/minimol/stability_candidates.py",
        "src/minimol/fluoro_model.py",
        "src/minimol/fluoro_projection.py",
        "src/minimol/lab_runtime.py",
    ]
    write(
        bundle / "model.json",
        dict(
            schema="minimol_stability_router_v1",
            seeds=[11, 29, 47],
            scale=training["train_scales"]["additive"],
            neural_parameters=95235,
            linear_parameters=602,
            total_parameters=95837,
            routing={
                "zero": "architectural_zero",
                "one": "additive_three_seed_mean",
                "two": "frozen_ridge",
            },
            reference_length_range=[37, 72],
            max_substitutions=2,
            units="ProteinGym processed ddG_ML_float score; higher means more stable",
            runtime_sha256={p: sha(p) for p in runtime},
            research_only=True,
            test_assessed=False,
            exploratory_post_outcome_hypothesis=True,
            weights_license="Apache-2.0",
            protocol_sha256=sha(CONFIG),
            source_run_manifest_sha256=sha(source / "manifest.json"),
        ),
    )
    write(
        bundle / "manifest.json",
        dict(files={p.name: sha(p) for p in bundle.iterdir() if p.is_file()}),
    )
    print(json.dumps(dict(metrics=measured, gate_passed=bool(advances))), flush=True)


def predict(bundle, records):
    import torch

    from minimol.fluoro_model import feature
    from minimol.fluoro_projection import physical
    from minimol.lab_runtime import numeric_predict
    from minimol.stability_candidates import additive_network, site_features

    root = Path(bundle)
    manifest = json.loads((root / "manifest.json").read_text())
    expected = {"model.json", "ridge.npz", "SOURCE_NOTICE.md", "LICENSE-WEIGHTS"} | {
        f"additive_seed{s}.pt" for s in [11, 29, 47]
    }
    if set(manifest["files"]) != expected:
        raise ValueError("incomplete router manifest")
    for name, digest in manifest["files"].items():
        p = root / name
        if Path(name).name != name or p.is_symlink() or sha(p) != digest:
            raise ValueError("router payload changed")
    model = json.loads((root / "model.json").read_text())
    if model["schema"] != "minimol_stability_router_v1":
        raise ValueError("router model schema required")
    for p, digest in model["runtime_sha256"].items():
        if sha(p) != digest:
            raise ValueError("router runtime changed")
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 id/reference/variant records required")
    counts = []
    sites = []
    masks = []
    dense = []
    for row in records:
        if not isinstance(row, dict) or set(row) != {"id", "reference", "variant"}:
            raise ValueError("id/reference/variant required")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("nonempty string id required")
        ref = row["reference"]
        var = row["variant"]
        if not isinstance(ref, str) or not 37 <= len(ref) <= 72:
            raise ValueError("pilot reference length37..72AA required")
        s, m = site_features(ref, var)
        counts.append(int(m.sum()))
        sites.append(s)
        masks.append(m)
        dense.append(feature(ref, var))
    counts = np.array(counts)
    output = np.zeros(len(records), np.float64)
    disagreement = [None] * len(records)
    torch.set_num_threads(2)
    single = np.flatnonzero(counts == 1)
    double = np.flatnonzero(counts == 2)
    if len(single):
        x = torch.from_numpy(np.stack(sites)[single])
        mask = torch.from_numpy(np.stack(masks)[single])
        results = []
        for seed in model["seeds"]:
            net = additive_network().eval()
            net.load_state_dict(
                torch.load(root / f"additive_seed{seed}.pt", map_location="cpu", weights_only=True)
            )
            with torch.inference_mode():
                results.append(net(x, mask).numpy() * model["scale"])
        values = np.stack(results)
        output[single] = values.mean(0)
        for i, value in zip(single, values.std(0), strict=True):
            disagreement[i] = float(value)
    if len(double):
        x = physical(np.stack(dense)[double])
        with np.load(root / "ridge.npz", allow_pickle=False) as arrays:
            output[double] = numeric_predict(arrays, x, "linear", False).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("nonfinite router prediction")
    return [
        dict(
            id=row["id"],
            stability_score=float(output[i]),
            mutation_count=int(counts[i]),
            branch="wt_zero" if counts[i] == 0 else "additive_mean" if counts[i] == 1 else "ridge",
            seed_disagreement=disagreement[i],
            disagreement_is_calibrated_uncertainty=False,
            model_parameters=model["total_parameters"],
            evaluated_parameters=0
            if counts[i] == 0
            else model["neural_parameters"]
            if counts[i] == 1
            else model["linear_parameters"],
            units=model["units"],
            research_only=True,
            test_assessed=False,
            exploratory_post_outcome_hypothesis=True,
        )
        for i, row in enumerate(records)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("--bundle")
    parser.add_argument("--input")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.action == "build":
        build()
    else:
        if not args.bundle or not args.input or not args.out:
            parser.error("--bundle,--input,--out required")
        if Path(args.out).exists():
            raise FileExistsError(args.out)
        write(args.out, predict(args.bundle, json.loads(Path(args.input).read_text())))


if __name__ == "__main__":
    main()
