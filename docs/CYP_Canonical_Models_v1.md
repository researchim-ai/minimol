# Six compact CYP research endpoints

6 December 2026. Eighteen fresh neural models (six endpoints × seeds 11/29/47),
plus matched Logistic and ExtraTrees controls per endpoint. Each single model has
207,217 parameters; the fixed three-seed mean uses 621,651. The six-endpoint
inference package contains 3,729,906 stored parameters and occupies 15,020,337 bytes.
These are binary substrate/inhibitor assays, not predictions of clinical clearance.

The archived test assessment covers all 7,917 rows. Below, values are fixed-three
ensemble / ExtraTrees (control selected using validation only):

- CYP2C9 substrate: average precision 0.42287 / 0.35232.
- CYP2C9 inhibition: average precision 0.73803 / 0.73841.
- CYP2D6 substrate: average precision 0.69205 / 0.65820.
- CYP2D6 inhibition: average precision 0.62235 / 0.65629.
- CYP3A4 substrate: AUROC 0.66546 / 0.62523.
- CYP3A4 inhibition: average precision 0.85722 / 0.83660.

Four point improvements, two losses. No positive difference survives the approximate
six-endpoint Bonferroni confidence adjustment. CYP2D6 inhibition is worse even after
adjustment: difference −0.03394, adjusted interval [−0.07341, −0.00070]. CYP3A4
inhibition has a positive nominal interval but not an adjusted one. All six neural
ensembles beat matched Logistic on point primary metric. Keep every result,
including losses. Average precision means sklearn average_precision_score, not
trapezoidal PR area. No all-task superiority or SOTA claim is supported.

The intervals use 2,000 paired scaffold-cluster weighted bootstrap draws, seed
20261206, conditional on frozen models and this archive. Repeated test structures
remain included. Identity and scaffold groups are disjoint between our repaired
inner train/validation and archived test. Inner splitting is our protocol, not the
original TDC leaderboard training protocol. Archive provenance is inherited, not
newly authenticated upstream. These are consumed public tests, not independent
laboratory validation. Across the wider project, 10/22 archived ADMET endpoints
have now been assessed; that does not clear rights or training for the other 12.

Training used TRAIN-only descriptor normalization, unweighted BCE, AdamW, batch
1024, at most 60 complete epochs and validation early stopping. All 18 models and
12 controls passed development verification. Predictions were persisted for all
six endpoints before test target decoding. All six cached metrics and intervals
were then independently recomputed. Do not select more hyperparameters or models
using these scored tests. Three additional CPU fits in the clean-copy reproduction
are technical verification, not new independent quality evidence.

Evidence paths in the local workspace:

- `artifacts/cyp_canonical_v1/development_verification/report.json`
- `artifacts/cyp_canonical_v1/test_assess_agent_run/assessment/report.json`
- `artifacts/cyp_canonical_v1/test_verify_agent_run/verification/report.json`
- `artifacts/cyp_canonical_v1/bundle_agent_run/package/report.json`
- `artifacts/clean_runtime_v1/research_replay.json`

Own tensors are Apache-2.0 under `configs/rights/model_weights_v9.json`.
The six reviewed data sources retain CC-BY-4.0 attribution and source-specific
notices in `LICENSES/TDC_CYP_Fresh_Model_Review_v1.md`. They are separate assets,
not relicensed as Apache-2.0. The source review is scoped to these six endpoints;
it does not clear every dataset in TDC or every historical project weight.

[Reproduction and installation](Clean_CPU_Installation_v1.md).
