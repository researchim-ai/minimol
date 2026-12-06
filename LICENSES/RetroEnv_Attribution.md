# RetroEnv data attribution and current use

Source: [LiteFold/RetroEnv-Curated](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated),
LiteFold, revision `59e54ce336297dca637e0d69b6b71eddd1c6c820`.
Derived from [LiteFold/RetroEnv](https://huggingface.co/datasets/LiteFold/RetroEnv).
Underlying routes: Samuel Genheden / Genheden & Bjerrum, PaRoutes v2,
[PaRoutes2.0 and USPTO-based models](https://zenodo.org/records/7341155),
DOI10.5281/zenodo.7341155. Source material includes USPTO patent reactions.

The curated dataset card and the upstream Zenodo deposit declare
[Creative Commons Attribution4.0 International](https://creativecommons.org/licenses/by/4.0/).
Retain creator/source credit, license link and notices; identify modifications.
This note records data attribution, not an authorization to copy or execute
environment/search/verifier software under an assumed data license.
Those code licenses and dependencies must be checked separately before adoption.

Minimol changes at this stage: no source rows modified; local public-task schema,
canonicalization and target-overlap audit. No private routes downloaded, no training,
no data or model redistribution. Public evaluation target structures were used
only for split identity/similarity auditing. Final private answers remain unopened.

Raw material stays in ignored `data/raw/retroenv_curated_v1`; generated reports
stay in ignored `artifacts/retroenv_public_audit_v1`. Per-file checksums and byte
limits are pinned in `configs/data/retroenv_curated_v1.json`.

The dataset verifier provides a computational benchmark, not measured laboratory
yield, experimental synthetic feasibility, toxicity, potency or clinical utility.
