# Install the unified local Minimol release

This candidate keeps code, runtime, own weights, attributed examples and source data
as separate assets. It is prepared locally; publishing is a separate action.

## Verify and unpack

From the candidate directory, using only Python's standard library:

```bash
python verify_release_v2.py . --unpack --out ../minimol-local
```

Every asset must match `release.json` and `SHA256SUMS`. The verifier checks the
complete archive listing before creating the destination, rejects path traversal,
links, file/directory collisions and Git/local database state in source, and never
overwrites an existing output. Checksums prove consistency with the manifest;
publisher authenticity requires obtaining its checksum from a trusted source.

The output contains `source`, `runtime`, `kit`, `cyp`, `mrna`, `stability`, `examples`,
`evidence` and `cyp-data`. `unpacked.json` records every extracted file hash.

## Install and run

Reference platform: Linux x86_64, Python 3.12, CPU. Create a virtual environment:

```bash
python3.12 -m venv ../minimol-env
../minimol-env/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r ../minimol-local/runtime/requirements-cpu-lock.txt
../minimol-env/bin/python -m pip install --no-deps ../minimol-local/runtime/minimol-0.1.0-py3-none-any.whl
../minimol-env/bin/minimol-release-demo ../minimol-local --out ../minimol-first-run
```

Dependency installation needs a package index or an existing wheelhouse. Verifying,
unpacking and inference use local files and do not download data or models. Install
the top-level runtime wheel from `runtime`; an older wheel embedded in the historical
kit is retained as provenance and must not replace the current runtime.

The single demo command exercises **27 inference configurations**: nine kit profiles,
12 CYP single/ensemble modes, two Sugimoto MRL modes and four species/mode stability
cases. Profiles and storage/seed variants are not 27 independently trained models.
It checks all unpacked file hashes, then writes prediction JSON, subprocess logs
and `report.json`. The six new RNA cases also compare against frozen model
predictions. These are native API checks, not new biological accuracy measurements
or throughput benchmarks. Outputs must be outside the unpacked release directory.

## What is included

- Code snapshot without Git history, local credentials, raw datasets or checkpoints.
- Four-task research kit and six-CYP weight bundle, retaining their original payloads.
- Separate 20k Sugimoto MRL and 25k shared human/mouse stability packages.
- Actual RNA VAL input examples with CC-BY-4.0 attribution and golden model predictions;
  experimental RNA targets and full RNA training tables are not included.
- Aggregate evidence, including limited/negative results and the failed MRL transfer.
- Separate six-CYP reproduction data under recorded CC-BY-4.0 terms. This asset
  includes already-consumed public benchmark targets; it is not fresh test evidence.

Source paths, download URLs and conditions for other data remain in
`source/DATASETS.md` and `source/configs/data/access_v3.json`. Listing a source is
not a claim that its full data are bundled. Optional CYP restoration is documented
in `source/docs/Clean_CPU_Installation_v1.md`; it is not needed for inference.

Own reviewed tensors use Apache-2.0 as recorded in
`source/configs/rights/model_weights_v11.json`; data and dependency licenses remain
separate. Model cards describe their actual task and quality limits. Stability
outputs are species-specific aggregate PC1 scores, not hours. The project does
not claim overall superiority to original Saluki, Carbon-X or Malinois from this demo.

The builder checks that every packaged Python module and console entry point in
the runtime wheel matches the exported source snapshot. It validates model manifests
and the new RNA tensors' recorded license bindings. Existing kits and earlier
release candidates are preserved. Nothing in this installation publishes remotely.
