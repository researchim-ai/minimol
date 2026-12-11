"""Assemble separate code/data/weights/runtime assets and a no-dependency bootstrap; no upload."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from stage_release_source_v1 import archive
from verify_release_v1 import sha, verify

from minimol import cyp_runtime, quickstart


def kit_archive_matches(directory, archive_path):
    m = json.loads((directory / "kit_manifest.json").read_text())
    expected = dict(m["files"], **{"kit_manifest.json": sha(directory / "kit_manifest.json")})
    actual = {}
    with tarfile.open(archive_path, "r:gz") as tar:
        for info in tar:
            prefix = "minimol-research-kit-v2/"
            if not info.isfile() or not info.name.startswith(prefix):
                raise ValueError("fixed kit files required")
            name = info.name[len(prefix) :]
            if name in actual:
                raise ValueError("duplicate kit member")
            h = hashlib.sha256()
            with tar.extractfile(info) as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            actual[name] = h.hexdigest()
    if actual != expected:
        raise ValueError("kit archive differs from verified kit directory")


def build(source_stage, wheel, kit, cyp, performance, out):
    stage, kit, cyp = map(lambda p: Path(p).resolve(), [source_stage, kit, cyp])
    stage_report = json.loads((stage / "report.json").read_text())
    hygiene = json.loads((stage / "source_hygiene.json").read_text())
    if hygiene["status"] != "PASS" or not hygiene["checked_history"]:
        raise ValueError("checked Git-free source export required")
    for name, key in [
        ("minimol-source-v1.tar.gz", "source_archive_sha256"),
        ("minimol-cyp-data-v1.tar.gz", "data_archive_sha256"),
    ]:
        if sha(stage / name) != stage_report[key]:
            raise ValueError("source/data export checksum mismatch")
    quickstart.kit_inputs(kit)
    kit_archive = kit.parent / "minimol-research-kit-v2.tar.gz"
    kit_archive_matches(kit, kit_archive)
    cyp_runtime.manifest(cyp)
    perf = Path(performance).resolve()
    pr = json.loads(perf.read_text())
    if (
        pr["status"] != "PASS"
        or len(pr["results"]) != 21
        or any(r["status"] != "PASS" for r in pr["results"])
    ):
        raise ValueError("complete 21-profile CPU measurement report required")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    assets = {}

    def add(source, role, license, root=None):
        source = Path(source)
        dest = out / source.name
        shutil.copyfile(source, dest)
        assets[dest.name] = dict(
            role=role, license=license, sha256=sha(dest), bytes=dest.stat().st_size
        )
        if root:
            assets[dest.name]["archive_root"] = root

    add(
        stage / "minimol-source-v1.tar.gz",
        "source",
        "Apache-2.0 project code; third-party source notices retained",
        "source",
    )
    add(
        stage / "minimol-cyp-data-v1.tar.gz",
        "cyp_data",
        "CC-BY-4.0 with source attribution",
        "cyp-data",
    )
    # Normalize only the outer directory name; preserve every checked payload byte.
    # The historical archive uses minimol-research-kit-v2/, bootstrap uses kit/.
    archive(kit, out / kit_archive.name)
    kit_copy = out / kit_archive.name
    assets[kit_copy.name] = dict(
        role="four_task_models",
        license="Apache-2.0 own tensors; source-specific notices retained",
        sha256=sha(kit_copy),
        bytes=kit_copy.stat().st_size,
        archive_root="kit",
        original_archive_sha256=sha(kit_archive),
        payload_manifest_sha256=sha(kit / "kit_manifest.json"),
    )
    archive(cyp, out / "minimol-cyp-weights-v1.tar.gz")
    p = out / "minimol-cyp-weights-v1.tar.gz"
    assets[p.name] = dict(
        role="six_cyp_models",
        license="Apache-2.0 own tensors; CC-BY source notices retained",
        sha256=sha(p),
        bytes=p.stat().st_size,
        archive_root="bundle",
    )
    add(wheel, "runtime_wheel", "Apache-2.0 project code; dependency licenses separate")
    add(
        stage / "source/requirements-cpu-lock.txt",
        "cpu_dependency_lock",
        "dependency-specific licenses",
    )
    add(
        perf,
        "cpu_performance_evidence",
        "Minimol benchmark metadata; not independent quality evidence",
    )
    add(Path(__file__).with_name("verify_release_v1.py"), "bootstrap_verifier", "Apache-2.0")
    instructions = """# Local Minimol release candidate

This folder is prepared locally; no public upload has been made.
Code, data and own weights are separate assets with recorded terms in release.json.

1. Verify and unpack using only Python's standard library:

   python verify_release_v1.py . --unpack --out ../minimol-unpacked

2. Create a Python 3.12 virtual environment. Install runtime dependencies using
   runtime/requirements-cpu-lock.txt and the CPU PyTorch index, then install the
   TOP-LEVEL runtime wheel copied to runtime/ with --no-deps. The kit's embedded
   older wheel remains historical; use the top-level wheel for current lab/data/demo tools.

   python3.12 -m venv ../minimol-env
   ../minimol-env/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r ../minimol-unpacked/runtime/requirements-cpu-lock.txt
   ../minimol-env/bin/python -m pip install --no-deps ../minimol-unpacked/runtime/minimol-0.1.0-py3-none-any.whl
   ../minimol-env/bin/minimol-demo doctor
   ../minimol-env/bin/minimol-demo run --kit ../minimol-unpacked/kit --cyp ../minimol-unpacked/bundle --out ../minimol-first-run

Unpacking is offline. Installing dependencies still requires a package index unless
you maintain your own wheelhouse. Tested platform: Linux x86_64/Python3.12 CPU.
Exact training reproduction also needs recorded training dependency versions;
the general CPU runtime lock is not a promise of matching every historical run.

The data archive covers six CYP endpoints only, including consumed public test
labels/predictions for reproduction. It is not all 54 catalog entries or RNA/GB1
training data. Data conditions/paths are in source/DATASETS.md. Restore/reproduction
instructions: source/docs/Clean_CPU_Installation_v1.md. Own CSV training and journal:
source/docs/CSV_Lab_v1.md. CPU measurements: report.json, with methodology in source/docs/CPU_Performance_v1.md.

Model profiles and seed/storage variants are not new independent models. No overall
superiority over Carbon-X or Malinois is claimed. Independent cohorts, external users,
and agent end-to-end performance remain unverified. SHA256 is a consistency check;
compare release.json's hash against an independently trusted publisher value when available.
"""
    (out / "INSTALL.md").write_text(instructions)
    assets["INSTALL.md"] = dict(
        role="installation_guide",
        license="Apache-2.0",
        sha256=sha(out / "INSTALL.md"),
        bytes=(out / "INSTALL.md").stat().st_size,
    )
    manifest = dict(
        schema="minimol_release_candidate_v1",
        published=False,
        assets=assets,
        profiles=dict(kit=9, cyp=12),
        data_scope="six CYP datasets only; includes consumed public test evidence",
        weight_policy="source/configs/rights/model_weights_v9.json",
        independent_quality_confirmation=False,
        external_user_acceptance=False,
        automatic_upload=False,
    )
    (out / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checks = {k: a["sha256"] for k, a in assets.items()} | {
        "release.json": sha(out / "release.json")
    }
    (out / "SHA256SUMS").write_text("\n".join(checks[k] + "  " + k for k in sorted(checks)) + "\n")
    verify(out)
    return dict(
        status="LOCAL_RELEASE_ASSETS_VERIFIED",
        assets=len(assets),
        total_bytes=sum(a["bytes"] for a in assets.values()),
        release_manifest_sha256=sha(out / "release.json"),
        uploaded=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source-stage", "wheel", "kit", "cyp", "performance", "out"]:
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.source_stage, a.wheel, a.kit, a.cyp, a.performance, a.out), indent=2))


if __name__ == "__main__":
    main()
