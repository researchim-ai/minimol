"""Frozen42k weights plus the completed newTEST quality receipt; no refitting."""

import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path

from minimol.stability_runtime import sha


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def build():
    from minimol.megascale_candidate import load

    source = Path("artifacts/megascale_cv_v1/package")
    test = Path("artifacts/megascale_holdout_v1/run")
    _, model, _ = load(source)
    assessment = json.loads((test / "assessment.json").read_text())
    verification = json.loads((test.parent / "verification.json").read_text())
    if (
        verification["status"] != "PASS"
        or verification["assessment_sha256"] != sha(test / "assessment.json")
        or not assessment["new_test_now_consumed"]
    ):
        raise ValueError("independently verified consumed newTEST receipt required")
    manifest = json.loads((test / "manifest.json").read_text())
    if verification["run_manifest_sha256"] != sha(test / "manifest.json"):
        raise ValueError("evaluated payload proof changed")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or (test / name).is_symlink() or sha(test / name) != digest:
            raise ValueError("evaluated TEST payload changed")
    config = Path("configs/research/megascale_holdout_v1.json")
    c = json.loads(config.read_text())
    if assessment["protocol_sha256"] != sha(config):
        raise ValueError("executed TEST protocol changed")
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("evaluated model/source changed")
    root = Path("artifacts/megascale_evaluated_v1/package")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, root / "model")
    shutil.copyfile(test / "assessment.json", root / "quality.json")
    shutil.copyfile(test.parent / "verification.json", root / "verification.json")
    write(
        root / "package.json",
        dict(
            schema="minimol_megascale_evaluated_v1",
            id="minimol-megascale-residual-42k-evaluated-v1",
            status="EVALUATED_RESEARCH_CANDIDATE"
            if assessment["observed_primary_gate_passed"]
            else "TEST_GATE_FAILED_RESEARCH_MODEL",
            parameters=model["parameters"],
            new_test_assessed=True,
            new_test_now_consumed=True,
            observed_primary_gate_passed=assessment["observed_primary_gate_passed"],
            runtime_sha256=sha(__file__),
            assessment_sha256=sha(root / "quality.json"),
            source_model_manifest_sha256=sha(source / "manifest.json"),
            weights_license="Apache-2.0",
            public_upload=False,
            default_series_promoted=False,
            profiles={
                "candidate": {"parameters": 42077, "test_method": "candidate"},
                "ridge": {"parameters": 602, "test_method": "ridge"},
            },
            quality_scope="Same-study14references/8components,37..72AA,1..2substitutions. Observed MAE/rank tradeoff, not formal noninferiority, all-baseline or independent-lab superiority.",
        ),
    )
    scores = assessment["reports"]
    lines = [
        "# MegaScale residual42k — evaluated research model",
        "",
        "Same frozen602parameter Ridge +3x13825residual networks; no refitting after TEST.",
        "New14reference/8component TEST is consumed. Earlier12reference TEST remains separately consumed.",
        "",
        "Observed component-macro MAE / Spearman:",
    ]
    for name, value in scores.items():
        lines.append(
            f"- {name}: {value['component_macro_mae']:.6f} / {value['component_macro_spearman']:.6f}"
        )
    lines += [
        "",
        "Candidate has lower observed MAE than Ridge but slightly lower rank correlation. Its paired component MAE interval versus Ridge includes zero; no statistically established Ridge superiority.",
        "Both frozen evaluated profiles are available: candidate42k (default) and the602parameter Ridge baseline. Providing the baseline does not change the preselected candidate or TEST comparison.",
        "The primary gate is a preregistered observed threshold, not a formal noninferiority test.",
        "37..72canonical amino acids,1..2nonsynonymous substitutions. WT outside the training contract is refused. Raw upstream ddG regression score, not established experimental calibration or clinical use.",
        "Original inner model records its pre-TEST creation status; evaluated API overlays the completed quality receipt without changing scores or weights.",
        "NumPy/Torch and matching current Minimol modules required. Fresh installed-wheel/dependency checks for this42kmodel remain unverified. Local package only; no public upload.",
    ]
    (root / "MODEL_CARD.md").write_text("\n".join(lines) + "\n")
    write(
        root / "manifest.json",
        dict(files={str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}),
    )
    archive = root.parent / "minimol-megascale-residual-42k-evaluated-v1.tar.gz"
    with (
        archive.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            info = tar.gettarinfo(
                str(path),
                arcname="minimol-megascale-residual-42k-evaluated-v1/"
                + str(path.relative_to(root)),
            )
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as payload:
                tar.addfile(info, payload)
    write(
        root.parent / "package_receipt.json",
        dict(
            archive=str(archive),
            archive_sha256=sha(archive),
            bytes=archive.stat().st_size,
            package_manifest_sha256=sha(root / "manifest.json"),
            training_fits=0,
            public_upload=False,
            builder_sha256=sha(__file__),
        ),
    )


def checked(package):
    root = Path(package)
    manifest = json.loads((root / "manifest.json").read_text())
    if not {"package.json", "quality.json", "verification.json"} <= set(manifest["files"]):
        raise ValueError("evaluated quality package required")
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
    if metadata["schema"] != "minimol_megascale_evaluated_v1" or metadata["runtime_sha256"] != sha(
        __file__
    ):
        raise ValueError("evaluated runtime changed")
    if metadata["assessment_sha256"] != sha(root / "quality.json"):
        raise ValueError("TEST quality receipt changed")
    quality = json.loads((root / "quality.json").read_text())
    if not quality["new_test_now_consumed"]:
        raise ValueError("completed consumed TEST receipt required")
    return root, metadata, quality


def predict(package, records, profile="candidate"):
    from minimol.megascale_candidate import predict as frozen_predict

    root, metadata, _ = checked(package)
    if profile not in {"candidate", "ridge"}:
        raise ValueError("explicit candidate or ridge profile required")
    if profile == "candidate":
        result = frozen_predict(root / "model", records)
    else:
        import numpy as np

        from minimol.fluoro_model import feature
        from minimol.fluoro_projection import physical
        from minimol.megascale_candidate import load

        model_root, model, _ = load(root / "model")
        if not isinstance(records, list) or not 1 <= len(records) <= 4096:
            raise ValueError("1..4096 records required")
        dense = []
        for row in records:
            if (
                not isinstance(row, dict)
                or set(row) != {"id", "reference", "variant"}
                or not isinstance(row["id"], str)
                or not row["id"]
            ):
                raise ValueError("nonempty id/reference/variant required")
            if not isinstance(row["reference"], str) or not 37 <= len(row["reference"]) <= 72:
                raise ValueError("reference37..72AA required")
            x = feature(row["reference"], row["variant"])
            if x[-5] not in [1, 2]:
                raise ValueError("one or two substitutions required")
            dense.append(x)
        x = physical(np.stack(dense))
        with np.load(model_root / "ridge.npz", allow_pickle=False) as arrays:
            values = ((x - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"] + arrays[
                "intercept"
            ].item()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite linear prediction")
        result = [
            dict(
                id=row["id"],
                stability_score=float(values[i]),
                method="ridge10",
                parameters=602,
                units=model["units"],
                seed_disagreement=None,
                disagreement_is_calibrated_uncertainty=False,
                research_only=True,
            )
            for i, row in enumerate(records)
        ]
    for row in result:
        row.update(
            model_id=metadata["id"]
            if profile == "candidate"
            else "minimol-megascale-ridge602-evaluated-v1",
            profile=profile,
            new_test_assessed=True,
            new_test_now_consumed=True,
            quality_scope=metadata["quality_scope"],
            quality_receipt_sha256=metadata["assessment_sha256"],
            evaluated_status=metadata["status"],
            public_upload=False,
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "inspect", "predict"])
    parser.add_argument("--package", default="artifacts/megascale_evaluated_v1/package")
    parser.add_argument("--input")
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=["candidate", "ridge"], default="candidate")
    args = parser.parse_args(argv)
    if args.action == "build":
        build()
        return
    if args.action == "inspect":
        _, model, quality = checked(args.package)
        result = dict(model=model, quality=quality)
    else:
        if not args.input:
            parser.error("--input required")
        result = predict(args.package, json.loads(Path(args.input).read_text()), args.profile)
    if args.out:
        write(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
