# Unified local release candidate v2

This integrates the nine-profile four-task kit, six CYP endpoints and the new
Sugimoto MRL / shared human-mouse stability packages into one verifiable local
distribution. Code, runtime, model weights, examples, evidence and CYP reproduction
data remain separate assets. It is not a new model-training or quality experiment.

Installation: [English](Unified_Release_Install_v2.md) /
[Русский](Unified_Release_Install_v2.ru.md). The first-run command is
`minimol-release-demo UNPACKED_DIRECTORY --out NEW_OUTPUT_DIRECTORY`.

The manifest records 27 inference configurations, not 27 new independent models.
Six new RNA cases include checked real VAL input annotations and golden model
predictions. The demo reads no experimental targets and performs no fitting.
The separate CYP data asset retains already-consumed target evidence for reproduction;
it is not needed to make predictions. Full RNA training datasets are not bundled.

Implementation:

- `scripts/check_release_source_v2.py`: scan every exported source file and its
  exact manifest without needing or copying Git history. The original repository's
  history is not changed or cleared by this export.
- `scripts/build_release_candidate_v2.py`: validate source/model/rights pins,
  compare all wheel Python modules and console entry points with exported source,
  normalize separate archive roots, bundle examples and retain negative evidence.
- `scripts/verify_release_v2.py`: standard-library validation before extraction,
  safe exclusive unpacking, complete extracted-file receipt.
- `minimol.release_demo`: checks the receipt and runs 27 native configurations on
  CPU, preserving logs, partial failures and exact/new-RNA prediction comparisons.

Build specification: `configs/research/release_candidate_v2.json`. Development
artifacts are under `artifacts/release_candidate_v2/`; they are not checked into Git.
Existing release v1 and frozen numerical modules/weights remain unchanged.

The dependency lock comes from the previously clean CPU installation. Reusing its
environment for installed acceptance is not a new dependency-resolution test.
Local source/installed reproduction does not establish independent-user acceptance,
independent-laboratory model quality or overall superiority over published models.
No remote publication occurs as part of this build.
