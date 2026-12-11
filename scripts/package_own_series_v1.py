"""Package only own RNA/CYP weights, notices and frozen inference examples; no Carbon/raw data."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from minimol import own_series as series


def package(source, legacy_examples, out, registry):
    source, legacy_examples, out = map(lambda p: Path(p).resolve(), [source, legacy_examples, out])
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("package must be separate from frozen source")
    # Verify existing native payloads before copying; no model fitting or new labels.
    for family in ["mrna", "stability", "cyp"]:
        series.checked_family(source, family)
    source_manifest = json.loads((source / "unpacked.json").read_text())
    example_manifest = json.loads((source / "examples/manifest.json").read_text())
    for name, digest in example_manifest["files"].items():
        if (
            series.sha(series.local(source, "examples/" + name)) != digest
            or source_manifest["files"].get("examples/" + name) != digest
        ):
            raise ValueError("frozen RNA example identity mismatch")
    legacy_report = json.loads((legacy_examples / "report.json").read_text())
    for endpoint in series.CYP_ENDPOINTS:
        for mode in ["single", "ensemble"]:
            name = f"{endpoint}-{mode}.json"
            if series.sha(legacy_examples / name) != legacy_report["files"][name]:
                raise ValueError("frozen CYP example identity mismatch")
    out.mkdir(parents=True, exist_ok=False)
    for family in ["mrna", "stability", "cyp"]:
        shutil.copytree(source / family, out / family)
    shutil.copyfile(registry, out / "registry.json")
    examples = out / "examples"
    examples.mkdir()
    rna_cases = {p["id"]: p for p in example_manifest["cases"]}
    for p in series.registry(out)["profiles"]:
        name = p["id"]
        if p["family"] == "cyp":
            value = dict(endpoint=p["context"], smiles=["CCO", "c1ccccc1", ""])
            series.write(examples / f"{name}.input.json", value)
            shutil.copyfile(legacy_examples / f"{name}.json", examples / f"{name}.reference.json")
        else:
            case = rna_cases[name]
            shutil.copyfile(source / "examples" / case["input"], examples / f"{name}.input.json")
            shutil.copyfile(
                source / "examples" / case["reference"], examples / f"{name}.reference.json"
            )
    (out / "README.md").write_text("""# Minimol own compact series v1 — local research package

Three families: RNA MRL, RNA aggregate stability and six molecular CYP endpoints.
Nine tasks/context endpoints,18single/ensemble profiles;24stored seed networks.
Profiles reuse weights; they are not18architectures. No Carbon model or raw
training/test tables are included. RNA examples retain their recorded source
notices in the respective family bundles. CYP example molecules are illustrative;
the empty SMILES exercises the native fixed-TRAIN-prior fallback.

Own weights Apache-2.0; source attribution/notices and limitations remain in each
family's MODEL_CARD.md/SOURCE_NOTICE.md/LICENSE-WEIGHTS. Models are research-only;
MRL is context-specific, stability is PC1 not hours, CYP probabilities are not
clinical risks. Consumed tests must not be used for further model selection.

Install the Minimol source/runtime and required chemistry dependencies, then:

```
minimol-lab series verify --root /absolute/path/to/this/package
minimol-lab series list --root /absolute/path/to/this/package
minimol-lab series inspect mrna-single --root /absolute/path/to/this/package
minimol-lab series examples --root /absolute/path/to/this/package --out /absolute/path/to/new-example-run
```

This archive is local preparation, not a public download. Example replay is a
functional check, not new biological accuracy. See docs/Own_Series_Runtime_v1.md.
""")
    series.write(
        out / "manifest.json",
        dict(
            schema="minimol_own_series_package_v1",
            files={str(p.relative_to(out)): series.sha(p) for p in out.rglob("*") if p.is_file()},
            source_receipt_sha256=series.sha(source / "unpacked.json"),
            legacy_example_report_sha256=series.sha(legacy_examples / "report.json"),
            package_script_sha256=series.sha(__file__),
            weights_license="Apache-2.0",
            includes_raw_datasets=False,
            includes_carbon_weights=False,
            public_upload=False,
        ),
    )
    return series.verify(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="artifacts/release_candidate_v2/unpacked")
    p.add_argument("--legacy-examples", default="artifacts/release_candidate_v2/source_demo/legacy")
    p.add_argument("--registry", default="configs/models/own_series_v1.json")
    p.add_argument("--out", default="artifacts/own_series_v1/package")
    args = p.parse_args()
    result = package(args.source, args.legacy_examples, args.out, args.registry)
    archive = Path(args.out).parent / "minimol-own-rna-cyp-v1.tar.gz"
    if archive.exists():
        raise ValueError("preserve existing package archive")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(args.out, arcname="minimol-own-series-v1")
    series.write(
        archive.with_suffix(archive.suffix + ".sha256.json"),
        dict(sha256=series.sha(archive), bytes=archive.stat().st_size),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
