"""Derive a relocatable model package; copy exact evaluated weights, no fitting."""

import json
import shutil
import tarfile
from pathlib import Path

from minimol.stability_runtime import PAYLOAD, runtime_hashes, sha, verify


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def build():
    source = Path("artifacts/stability_evaluated_v1/package")
    old_manifest = json.loads((source / "manifest.json").read_text())
    for name, digest in old_manifest["files"].items():
        p = Path(name)
        if (
            p.is_absolute()
            or ".." in p.parts
            or (source / p).is_symlink()
            or sha(source / p) != digest
        ):
            raise ValueError("evaluated source package changed")
    original = json.loads((source / "model/model.json").read_text())
    quality = json.loads((source / "quality.json").read_text())
    verification = json.loads((source / "verification.json").read_text())
    if not quality["test_now_consumed"] or verification["assessment_sha256"] != sha(
        source / "quality.json"
    ):
        raise ValueError("recorded evaluated weights/quality required")
    root = Path("artifacts/stability_portable_v1/package")
    root.mkdir(parents=True, exist_ok=False)
    for name in PAYLOAD - {"model.json", "quality.json", "verification.json"}:
        shutil.copyfile(source / "model" / name, root / name)
    for name in ["quality.json", "verification.json"]:
        shutil.copyfile(source / name, root / name)
    write(
        root / "model.json",
        dict(
            schema="minimol_stability_portable_v1",
            id="minimol-stability-router-96k-research-v1",
            package_revision="portable-v1",
            parameters=95837,
            seeds=original["seeds"],
            scale=original["scale"],
            reference_length_range=[37, 72],
            max_substitutions=2,
            units=original["units"],
            runtime_sha256=runtime_hashes(),
            assessment_sha256=sha(root / "quality.json"),
            weights_license="Apache-2.0",
            source_package_manifest_sha256=sha(source / "manifest.json"),
            limitations="Same-study37..72AA domains, at most2substitutions; not family/lab transfer, calibrated kcal/mol, clinical or all-baseline superiority. Ridge MAE interval includes zero; ExtraTrees MAE is lower.",
        ),
    )
    write(root / "manifest.json", dict(files={name: sha(root / name) for name in sorted(PAYLOAD)}))
    result = verify(root)
    archive = root.parent / "minimol-stability-router-96k-portable-v1.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        tar.add(root, arcname="minimol-stability-router-96k-portable-v1")
    write(
        root.parent / "package_receipt.json",
        dict(
            status="PORTABLE_PACKAGE_CREATED",
            archive=str(archive),
            archive_sha256=sha(archive),
            bytes=archive.stat().st_size,
            source_manifest_sha256=sha(source / "manifest.json"),
            package_manifest_sha256=sha(root / "manifest.json"),
            unchanged_weights={
                name: sha(root / name)
                for name in [
                    "additive_seed11.pt",
                    "additive_seed29.pt",
                    "additive_seed47.pt",
                    "ridge.npz",
                ]
            },
            verification=result,
            training_fits=0,
            public_upload=False,
            builder_sha256=sha(__file__),
        ),
    )


if __name__ == "__main__":
    build()
