# First run: environment check and local model demonstration

The `minimol-demo` command gives a new user one entry point for checking an
installation and running the supported packaged models. It uses local bundles;
it does not download data, train weights, or evaluate biological test labels.

Install from the checkout with `python -m pip install -e ".[chem]"`, then:

```bash
minimol-demo doctor
```

This checks Python and installed dependency versions using package metadata. PASS
means required package metadata is present, not that every import or CUDA works.
No models are loaded, CUDA is not initialized, and no network request is made.
Missing packages produce INCOMPLETE and a nonzero exit code. This check covers
molecule/RNA inference dependencies, not every optional LLM/VLM training backend.

With separately obtained, unpacked model packages:

```bash
minimol-demo run --kit /path/to/kit --cyp /path/to/cyp-bundle --out artifacts/first-run
```

Supply either bundle or both. The kit runs its nine fixed profiles on its own
checksummed examples. CYP runs all six endpoints in single and ensemble modes,
using ethanol, benzene and an empty SMILES to exercise the marked invalid-input
fallback. With both packages this is **21 inference configurations**, not 21 newly
trained models or quality wins. All inference is CPU; the previous PyTorch thread
count is restored after the run. There is no CUDA performance claim.

The kit must have its `kit_manifest.json`; the separate CYP directory must have
its `manifest.json`. Pass unpacked directories, not .tar.gz files. Model files are
not included in Git. Available local packages in the development workspace:

- `artifacts/research_kit_v2/build_agent_run/release/kit`
- `artifacts/cyp_canonical_v1/bundle_agent_run/package/bundle`

For this workspace, the runnable equivalent is:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.quickstart run \
  --kit artifacts/research_kit_v2/build_agent_run/release/kit \
  --cyp artifacts/cyp_canonical_v1/bundle_agent_run/package/bundle \
  --out artifacts/my-first-run
```

## Outputs and failures

The output directory must be new and separate from the input model directories.
Existing runs are never overwritten. Each successful configuration writes a JSON
prediction file; `report.json` lists statuses, row counts, file hashes, package
versions and elapsed times. Timings are demonstration diagnostics, not comparable
throughput measurements. Inputs are illustrative, not experimental observations.

The exit code is zero only when all requested inference jobs pass. A missing or
invalid bundle produces a failed report. An individual profile failure remains
visible while other jobs are attempted; inspect the reported exception type and
re-run the corresponding native CLI for a traceback. Fix the installation/input
and choose a new output directory. No checkpoint is changed by this process.

The kit file checksums and runtime-specific model manifests are checked before
using their inputs or weights. These are consistency checks, not cryptographic
proof of who published an arbitrary downloaded manifest. Use packages from a
trusted source and compare their independently obtained checksums.

## Completed local verification

- Source checkout: 9 kit profiles + 12 CYP modes PASS.
- Newly built wheel: same 21 configurations PASS outside the checkout, with
  original checkout/data access blocked and separately copied bundles.
- Every prediction file hash matched the source-run file exactly.
- Package dependencies came from the previously clean-resolved CPU environment;
  this new wheel check is not another independent dependency-resolution test.
- Five new tests cover incomplete environments, output preservation, unsafe paths,
  example tampering, partial failures, thread restoration and failure exit status.

Evidence: `artifacts/onboarding_v1/source_demo/report.json`,
`artifacts/onboarding_v1/installed_demo/report.json`, and
`artifacts/onboarding_v1/installed_acceptance.json`. No weights were trained and
no new biological-quality or external-user acceptance result is claimed.
