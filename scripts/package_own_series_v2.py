"""Extend the frozen own-series package with selected own Solv/BBB/GB1 native bundles."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from minimol import own_series as core
from minimol import own_series_v2 as series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core", default="artifacts/own_series_v1/package")
    p.add_argument("--kit", default="artifacts/release_candidate_v2/unpacked/kit")
    p.add_argument("--references", default="artifacts/release_candidate_v2/source_demo/legacy")
    p.add_argument("--out", default="artifacts/own_series_v2/package")
    a = p.parse_args()
    root, kit, references = (
        Path(a.out).resolve(),
        Path(a.kit).resolve(),
        Path(a.references).resolve(),
    )
    if any(
        root.is_relative_to(Path(x).resolve()) or Path(x).resolve().is_relative_to(root)
        for x in [a.core, a.kit, a.references]
    ):
        raise ValueError("new package must be separate from source inputs")
    core.verify(a.core)
    m = json.loads((kit / "kit_manifest.json").read_text())
    report = json.loads((references / "report.json").read_text())
    entries = {p["id"]: p for p in m["configurations"]}
    for name in series.EXTRAS:
        entry = entries[name]
        if core.sha(kit / entry["directory"] / "report.json") != entry["bundle_manifest_sha256"]:
            raise ValueError("kit source report mismatch")
        for path, digest in m["files"].items():
            if (
                path.startswith(entry["directory"] + "/")
                and core.sha(core.local(kit, path)) != digest
            ):
                raise ValueError("kit source payload changed")
        if core.sha(kit / entry["input_example"]) != m["files"][entry["input_example"]]:
            raise ValueError("kit input example changed")
        if core.sha(references / (name + ".json")) != report["files"][name + ".json"]:
            raise ValueError("frozen native reference changed")
        series.native_contract(kit, name)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(a.core, root / "core")
    shutil.copyfile(series.DEFAULT_REGISTRY, root / "registry.json")
    (root / "models").mkdir()
    (root / "examples").mkdir()
    for name in series.EXTRAS:
        entry = entries[name]
        shutil.copytree(kit / entry["directory"], root / "models" / name)
        shutil.copyfile(kit / entry["input_example"], root / "examples" / f"{name}.input.json")
        shutil.copyfile(references / (name + ".json"), root / "examples" / f"{name}.reference.json")
    core.write(
        root / "examples/molecule-panel.input.json",
        [
            dict(id="ethanol", smiles="CCO"),
            dict(id="benzene", smiles="c1ccccc1"),
            dict(id="invalid", smiles=""),
        ],
    )
    core.write(
        root / "examples/gb1-ranking.input.json",
        [dict(amino_acids=s, assay_id="SPG1_STRSG_Wu_2016") for s in ["VDGV", "ADGV", "VDGA"]],
    )
    (root / "README.md").write_text("""# Minimol own series v2 — extended local research package

Own RNA/CYP core plus aqueous solubility, optional BBB/logBB research screen,
and Wu2016 GB1 fitness ranking.6families,12task contracts,23profiles; modes reuse
weights and are not23architectures. No Carbon or raw training/test tables.
Preserved native notices/LICENSE/report accompany every bundle. No new fit or
new quality assessment. BBB has no confirmed primary gain and is excluded from
default molecule panels; adding it requires --include-bbb-screen.

Install Minimol runtime with PyTorch/RDKit and use an explicit package root:

```
minimol-lab series verify --root /path/to/this/package
minimol-lab series examples --root /path/to/this/package --out /path/to/new-run
minimol-lab series panel --root /path/to/this/package --input /path/to/this/package/examples/molecule-panel.input.json --out /path/to/new-panel.json
minimol-lab series rank-variants --root /path/to/this/package --input /path/to/this/package/examples/gb1-ranking.input.json --out /path/to/new-ranking.json
```

A panel is a set of independent endpoint predictions, not drug suitability,
clinical risk or experimental validity. Invalid inputs retain native nulls or
flagged fixed-TRAIN-prior/median fallbacks; no silent dropping. GB1 ranking is
limited to the exact four-site assay; seed disagreement is not calibrated
uncertainty. Models/tests remain under their existing measured limitations.
This package is locally prepared, not publicly uploaded. Own eligible weights
Apache-2.0; original data attribution remains separate in native source notices.
See docs/Own_Series_Extended_v2.md in the source checkout.
""")
    core.write(
        root / "manifest.json",
        dict(
            schema="minimol_own_series_package_v2",
            files={str(p.relative_to(root)): core.sha(p) for p in root.rglob("*") if p.is_file()},
            core_manifest_sha256=core.sha(Path(a.core) / "manifest.json"),
            kit_manifest_sha256=core.sha(kit / "kit_manifest.json"),
            builder_sha256=core.sha(__file__),
            new_training=False,
            new_quality_assessment=False,
            public_upload=False,
            carbon_required=False,
        ),
    )
    result = series.verify(root)
    archive = root.parent / "minimol-own-extended-v2.tar.gz"
    with archive.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as tar:
        tar.add(root, arcname="minimol-own-extended-v2")
    core.write(
        root.parent / "archive.json",
        dict(path=str(archive), sha256=core.sha(archive), bytes=archive.stat().st_size),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
