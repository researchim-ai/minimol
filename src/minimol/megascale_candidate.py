"""Data-free CPU inference for the TRAIN-CV-selected development candidate."""

import argparse
import importlib
import json
import shutil
from pathlib import Path

import numpy as np

from minimol.stability_runtime import sha

MODULES = (
    "minimol.megascale_candidate",
    "minimol.megascale_cv",
    "minimol.fluoro_model",
    "minimol.fluoro_projection",
    "minimol.stability_candidates",
    "minimol.stability_runtime",
)


def module_hashes():
    return {name: sha(importlib.import_module(name).__file__) for name in MODULES}


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def build():
    run = Path("artifacts/megascale_cv_v1/run")
    root = Path("artifacts/megascale_cv_v1/package")
    report = json.loads((run / "report.json").read_text())
    verification = json.loads((run.parent / "verification.json").read_text())
    if (
        verification["status"] != "PASS"
        or verification["run_manifest_sha256"] != sha(run / "manifest.json")
        or not report["validation_advance"]
    ):
        raise ValueError("independently verified advancing development recipe required")
    manifest = json.loads((run / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or (run / path).is_symlink()
            or sha(run / path) != digest
        ):
            raise ValueError("TRAIN-CV/final model payload changed")
    config = Path("configs/research/megascale_cv_v1.json")
    if report["protocol_sha256"] != sha(config):
        raise ValueError("executed CV protocol changed")
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("executed source/data changed")
    final = run / "final"
    model = json.loads((final / "model_lock.json").read_text())
    method = model["method"]
    neural = method.startswith("residual")
    seeds = [11, 29, 47] if neural else []
    root.mkdir(exist_ok=False)
    for name in ["ridge.npz"] + [f"residual_seed{s}.pt" for s in seeds]:
        shutil.copyfile(final / name, root / name)
    shutil.copyfile("LICENSE", root / "LICENSE-WEIGHTS")
    shutil.copyfile("LICENSES/MegaScale_Expansion_v1.md", root / "SOURCE_NOTICE.md")
    write(
        root / "quality.json",
        dict(
            status="TRAIN_CV_AND_DEVELOPMENT_ONLY",
            validation=report["validation_reports"],
            train_cv_selected=report["cv_reports"][method],
            train_references=219,
            train_components=43,
            validation_references=10,
            validation_components=8,
            validation_advance=True,
            selection_sha256=sha(run / "selection.json"),
            source_report_sha256=sha(run / "report.json"),
            test_assessed=False,
            new_test_cohort="megascale_expansion_v1:14references/8components",
            note="Hypothesis motivated by earlier validation results; not independent confirmation. Old12proteinTEST remains consumed; new14proteinTEST remains sealed.",
        ),
    )
    write(
        root / "model.json",
        dict(
            schema="minimol_megascale_candidate_v1",
            id="minimol-megascale-train-cv-development-v1",
            method=method,
            seeds=seeds,
            scale=model["scale"],
            strength=float(method[len("residual") :]) if neural else 0,
            parameters=602 + 13825 * len(seeds),
            runtime_sha256=module_hashes(),
            quality_sha256=sha(root / "quality.json"),
            source_final_lock_sha256=sha(final / "model_lock.json"),
            units="Raw upstream MegaScale ddG_ML regression score; not established experimental calibration",
            reference_length_range=[37, 72],
            substitution_counts=[1, 2],
            weights_license="Apache-2.0",
            scope="Same-study short-domain research candidate, TRAIN-CV plus development validation only; newTEST unassessed.",
        ),
    )
    write(
        root / "manifest.json", dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    )


def load(package):
    root = Path(package)
    manifest = json.loads((root / "manifest.json").read_text())
    basic = {"model.json", "quality.json", "ridge.npz", "LICENSE-WEIGHTS", "SOURCE_NOTICE.md"}
    allowed = basic | {f"residual_seed{s}.pt" for s in [11, 29, 47]}
    if set(manifest["files"]) not in [basic, allowed]:
        raise ValueError("exact candidate file contract required")
    if any(p.is_symlink() for p in root.iterdir()) or {p.name for p in root.iterdir()} != set(
        manifest["files"]
    ) | {"manifest.json"}:
        raise ValueError("unexpected candidate file/symlink")
    for name, digest in manifest["files"].items():
        if sha(root / name) != digest:
            raise ValueError("candidate payload changed")
    model = json.loads((root / "model.json").read_text())
    if (
        model["schema"] != "minimol_megascale_candidate_v1"
        or model["runtime_sha256"] != module_hashes()
    ):
        raise ValueError("candidate runtime changed")
    if sha(root / "quality.json") != model["quality_sha256"]:
        raise ValueError("quality receipt changed")
    quality = json.loads((root / "quality.json").read_text())
    if quality["test_assessed"]:
        raise ValueError("development-only quality receipt required")
    if model["method"] not in {
        "ridge1",
        "ridge10",
        "ridge100",
        "residual0.1",
        "residual0.25",
        "residual0.5",
    }:
        raise ValueError("fixed selected method required")
    neural = model["method"].startswith("residual")
    if (neural and set(manifest["files"]) != allowed) or (
        not neural and (model["seeds"] or set(manifest["files"]) != basic)
    ):
        raise ValueError("weights must match selected method")
    if neural and (
        model["seeds"] != [11, 29, 47]
        or model["strength"] not in [0.1, 0.25, 0.5]
        or not np.isfinite(model["scale"])
        or model["scale"] <= 0
    ):
        raise ValueError("fixed residual recipe required")
    if model["parameters"] != 602 + (41475 if neural else 0):
        raise ValueError("candidate size differs")
    return root, model, quality


def predict(package, records):
    import torch

    from minimol.fluoro_model import feature
    from minimol.fluoro_projection import physical
    from minimol.megascale_cv import residual_network
    from minimol.stability_candidates import site_features

    root, model, _ = load(package)
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 records required")
    dense = []
    site = []
    masks = []
    for row in records:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "reference", "variant"}
            or not isinstance(row["id"], str)
            or not row["id"]
        ):
            raise ValueError("nonempty id/reference/variant required")
        ref = row["reference"]
        var = row["variant"]
        if not isinstance(ref, str) or not 37 <= len(ref) <= 72:
            raise ValueError("reference37..72AA required")
        s, m = site_features(ref, var)
        if int(m.sum()) not in [1, 2]:
            raise ValueError("one or two substitutions required; WT not in training contract")
        dense.append(feature(ref, var))
        site.append(s)
        masks.append(m)
    x = physical(np.stack(dense))
    with np.load(root / "ridge.npz", allow_pickle=False) as arrays:
        base = ((x - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"] + arrays[
            "intercept"
        ].item()
    prediction = base.copy()
    disagreement = [None] * len(records)
    if model["seeds"]:
        torch.set_num_threads(2)
        x = torch.from_numpy(np.stack(site))
        mask = torch.from_numpy(np.stack(masks))
        corrections = []
        for seed in model["seeds"]:
            net = residual_network().eval()
            net.load_state_dict(
                torch.load(root / f"residual_seed{seed}.pt", map_location="cpu", weights_only=True)
            )
            with torch.inference_mode():
                corrections.append(net(x, mask).numpy() * model["scale"])
        corrections = np.stack(corrections)
        prediction += model["strength"] * corrections.mean(0)
        disagreement = (model["strength"] * corrections.std(0)).astype(float).tolist()
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite candidate output")
    return [
        dict(
            id=row["id"],
            stability_score=float(prediction[i]),
            seed_disagreement=disagreement[i],
            disagreement_is_calibrated_uncertainty=False,
            model_id=model["id"],
            parameters=model["parameters"],
            method=model["method"],
            units=model["units"],
            quality_scope=model["scope"],
            research_only=True,
            new_test_assessed=False,
            quality_receipt_sha256=model["quality_sha256"],
        )
        for i, row in enumerate(records)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "inspect", "predict"])
    parser.add_argument("--package", default="artifacts/megascale_cv_v1/package")
    parser.add_argument("--input")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.action == "build":
        build()
        return
    if args.action == "inspect":
        _, model, quality = load(args.package)
        result = dict(model=model, quality=quality)
    else:
        if not args.input:
            parser.error("--input required")
        result = predict(args.package, json.loads(Path(args.input).read_text()))
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        with Path(args.out).open("x") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
