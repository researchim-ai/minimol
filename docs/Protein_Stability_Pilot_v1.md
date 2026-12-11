# Compact measured protein-stability pilot

New endpoint outside Carbon-A CDS annotation: measured folding-stability effects
of substitutions across short protein domains. It is separate from GFP brightness.
PHOT/LOV fluorescence was not assumed equivalent to GFP and was not pooled here.

## Sources and split

Scientific protocol: `configs/research/protein_stability_v1.json`.
Direct URLs, revisions, hashes and local paths: `configs/data/protein_stability_v1.json`.
Conditions/attribution: `LICENSES/Protein_Stability_v1.md`.
Original deposit: https://zenodo.org/records/7992926 (CC-BY-4.0).
Paper: https://doi.org/10.1038/s41586-023-06328-6 .

The cached ProteinGym subset has 64 Tsuboyama2023 assays, 117,811 variants,
references of 37–72AA; it is not the whole original MegaScale collection.
Same-UniProt references or edit-similarity>=0.5 share a component. Similarity
means `1 - Levenshtein_distance/max_length`, not aligned identity percentage or
validated family classification. All 64 references form separate components under
this screen; remote homology can remain. Component ordering uses fixed SHA-256,
not observed labels.

- TRAIN: 40 proteins / 69,969 variants.
- Development validation: 12 proteins / 24,775 variants.
- Reserved TEST: 12 proteins / 23,067 variants.

Exact substitution reconstruction and publisher counts pass for all assays.
Exact variant sequences cannot cross roles; single/double substitutions occur
in each role. Split membership persists before explicit numeric queries, which
request only TRAIN/validation assays. No TEST-target array is created. All roles'
inputs are audited. Arrow filters on mixed shards are **not a byte-level target
isolation guarantee**. This is a new task cohort in the current workflow, not a
private contamination-free benchmark or independent-lab confirmation.

## Fixed fit and evidence

Three networks trained from scratch: seeds11/29/47, 1,000updates, batch2,048,
AdamW, inverse-assay-size weighted squared error. The601 mutation/context features
use the physical projection; no GFP weights/brightness labels transfer. TRAIN
target mean/std use float64. Identical sample weights go to Ridge/ExtraTrees.
No architecture search or early stopping. Each model has **85,377parameters**;
three-seed mean stores/evaluates **256,131parameters**.

Predeclared main comparison: fixed neural mean versus ExtraTrees on mean
per-protein validation Spearman. Per-seed and Ridge comparisons remain visible.
The development-best seed is not an unbiased test result.

- Neural mean: Spearman **0.578684**, macro MAE **0.752598**.
- Fixed seed11: **0.584055**, MAE **0.737315**.
- Seed29: **0.571987**; seed47: **0.553537**.
- ExtraTrees: **0.486838**, MAE **0.733613**.
- Ridge: **0.571704**, MAE **0.717410**.
- TRAIN-only constant: correlation undefined, MAE **0.938499**.

Neural mean beats ExtraTrees correlation on11/12 proteins, delta+0.091846;
versus Ridge6/12, delta only+0.006980. Descriptive post-outcome protein bootstrap
(20,000draws, seed20261208) gives delta intervals [0.0253,0.1610] versus ExtraTrees
and [-0.0289,0.0440] versus Ridge. Exchangeable-protein resampling does not establish
cross-family/study superiority. Ridge has better aggregate MAE. No overall quality
win, TEST assessment or default-series promotion is claimed.

Output is ProteinGym processed `ddG_ML_float`, higher means more stable. Do not
advertise calibrated kcal/mol accuracy, in-vivo stability, arbitrary-protein
fitness or pathogenicity prediction. Measured scope is short domains37–72AA.
The fit/control suite took about34.5seconds on this host's RTX3090TiGPU0;
preparation/verification are additional, not a portable throughput guarantee.

## Native inference and checks

Input JSON: list of `id`, `reference`, `variant`. Native profiles: `seed11` or
`mean`. Output includes score, actual parameter count and research scope.
Seed disagreement is not calibrated uncertainty. Payload/runtime changes,
malformed sequences and unknown profiles are refused.

```bash
PYTHONPATH=src .venv/bin/python -m minimol.protein_stability_inference predict \
  artifacts/protein_stability_v1/run \
  --input artifacts/protein_stability_v1/example_input.json \
  --out /tmp/minimol-stability-predictions.json --profile mean
```

Seven methods' saved validation metrics independently replay. Native CPU inference
with reconstructed features matches GPU predictions on48 distributed validation
variants within2.39e-7. Numerical Ridge/ExtraTrees exports also replay.
Evidence: `artifacts/protein_stability_v1/verification.json` and `execution_report.json`.

## Execution recovery and reproducibility

After all fits/predictions/report persisted, the original runner failed trying
to overwrite `status.json` with an exclusive-create JSON helper. Original
source/protocol/logs are preserved. `scripts/finalize_protein_stability_v1.py`
verified complete payloads and appended `completion.json`/manifest **without
refitting**. Initial `status.json` is a historical RUNNING event; `completion.json`
is terminal. Independent numerical verification then passed.

For a future intentional rerun, `scripts/train_protein_stability_v2.py` plus
`configs/research/protein_stability_runner_v2.json` fixes only the completion-event
path and writes to `run_v2`, using the same prepared-data/scientific recipe.
This corrected runner has not been used for an additional fit here.

## Next

Keep12TEST proteins sealed. Diagnose offsets, high-error substitutions and
single/double-mutant breakdowns on development data. Compare one bounded
Ridge-residual or richer-local-context candidate using matched updates/seeds.
Freeze recipe, payloads, primary metric and paired comparisons before a single
TEST assessment. Broader sources require reference-overlap checks; row-hash splits
alone do not establish protein transfer. Stable RNA/CYP/Solv/GB1 bundles and
consumed GFP cohorts remain unchanged. No public upload is performed.
