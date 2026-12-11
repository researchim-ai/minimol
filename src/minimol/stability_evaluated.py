"""Local evaluated stability candidate; immutable weights plus current quality receipt."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from minimol.agent_rna import sha
from minimol.carbon_lab import write


def build():
    source = Path("artifacts/stability_router_v1/bundle")
    test = Path("artifacts/stability_holdout_v1")
    assessment = json.loads((test / "assessment.json").read_text())
    verification = json.loads((test / "verification.json").read_text())
    if (
        verification["status"] != "PASS"
        or verification["assessment_sha256"] != sha(test / "assessment.json")
        or not assessment["test_now_consumed"]
    ):
        raise ValueError("independently verified consumed TEST assessment required")
    if not assessment["observed_primary_gate_passed"]:
        raise ValueError("predeclared observed TEST gate did not pass")
    protocol = json.loads(Path("configs/research/stability_holdout_v1.json").read_text())
    if assessment["protocol_sha256"] != sha("configs/research/stability_holdout_v1.json"):
        raise ValueError("TEST protocol changed")
    for path, digest in protocol["pins"].items():
        if sha(path) != digest:
            raise ValueError("evaluated model/source changed")
    root = Path("artifacts/stability_evaluated_v1/package")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, root / "model")
    shutil.copyfile(test / "assessment.json", root / "quality.json")
    shutil.copyfile(test / "verification.json", root / "verification.json")
    write(
        root / "package.json",
        dict(
            schema="minimol_stability_evaluated_v1",
            id="minimol-stability-router-96k-research-v1",
            status="LOCAL_EVALUATED_RESEARCH_CANDIDATE",
            parameters=95837,
            test_assessed=True,
            test_now_consumed=True,
            public_upload=False,
            weights_license="Apache-2.0",
            source_notice="model/SOURCE_NOTICE.md",
            runtime_sha256=sha(__file__),
            original_bundle_manifest_sha256=sha(source / "manifest.json"),
            assessment_sha256=sha(test / "assessment.json"),
            limitation="Same-study37..72AA domains, at most2substitutions; not family/lab transfer, clinical or all-baseline superiority.",
        ),
    )
    (root / "MODEL_CARD.md").write_text(
        "# Minimol stability router96k — evaluated research candidate\n\n"
        "Three own31,745parameter additive networks for single substitutions; "
        "own602parameter Ridge for doubles. WT score is architectural zero.\n\n"
        "Reserved TEST12proteins/23,067variants: macroMAE0.820593, "
        "Spearman0.614232. Ridge0.831518/0.599581; ExtraTrees0.807399/0.575705. "
        "MAE gain versus Ridge is1.31%; its descriptive protein-bootstrap interval includes zero. "
        "No all-baseline or independent-lab superiority. No further tuning on this consumed TEST.\n\n"
        "Weights are unchanged from the pre-TEST snapshot. Historical inner model metadata "
        "records its creation-time unassessed status; this package and the evaluated API "
        "supply the subsequent frozen quality receipt.\n\n"
        "Input: id/reference/variant;37..72canonical amino acids;0..2substitutions. "
        "Output: processed ProteinGym ddG_ML_float score, higher means more stable; "
        "not established calibrated kcal/mol or in-vivo stability. Seed disagreement is not "
        "calibrated uncertainty. Runtime requires this repository and its existing dependencies; "
        "fresh-machine installation is unverified. Local only, no public upload.\n",
        encoding="utf-8",
    )
    write(
        root / "manifest.json",
        dict(files={str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}),
    )
    archive = root.parent / "minimol-stability-router-96k-research-v1.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        tar.add(root, arcname="minimol-stability-router-96k-research-v1")
    write(
        root.parent / "package_receipt.json",
        dict(
            archive=str(archive),
            archive_sha256=sha(archive),
            bytes=archive.stat().st_size,
            package_manifest_sha256=sha(root / "manifest.json"),
            training_fits=0,
            builder_sha256=sha(__file__),
            public_upload=False,
        ),
    )


def predict(package, records):
    from minimol.stability_router import predict as frozen_predict

    root = Path(package)
    manifest = json.loads((root / "manifest.json").read_text())
    if not {"package.json", "quality.json", "verification.json"} <= set(manifest["files"]):
        raise ValueError("incomplete evaluated package")
    for name, digest in manifest["files"].items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or (root / path).is_symlink()
            or sha(root / path) != digest
        ):
            raise ValueError("evaluated package payload changed")
    metadata = json.loads((root / "package.json").read_text())
    if metadata["schema"] != "minimol_stability_evaluated_v1" or metadata["runtime_sha256"] != sha(
        __file__
    ):
        raise ValueError("evaluated runtime changed")
    if sha(root / "quality.json") != metadata["assessment_sha256"]:
        raise ValueError("quality receipt changed")
    quality = json.loads((root / "quality.json").read_text())
    if not quality["test_now_consumed"]:
        raise ValueError("consumed evaluation receipt required")
    result = frozen_predict(root / "model", records)
    for row in result:
        row.update(
            test_assessed=True,
            test_now_consumed=True,
            model_id=metadata["id"],
            quality_scope=metadata["limitation"],
            quality_receipt_sha256=metadata["assessment_sha256"],
            public_upload=False,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "predict"])
    parser.add_argument("--package", default="artifacts/stability_evaluated_v1/package")
    parser.add_argument("--input")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.action == "build":
        build()
    else:
        if not args.input or not args.out:
            parser.error("--input and --out required")
        if Path(args.out).exists():
            raise FileExistsError(args.out)
        write(args.out, predict(args.package, json.loads(Path(args.input).read_text())))


if __name__ == "__main__":
    main()
