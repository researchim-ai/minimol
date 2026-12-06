# EncoderMix20 versus published Malinois: completed comparison

The fixed compact candidate is numerically better in test mean absolute error,
but does not establish statistically clear or universal superiority.

## Test: original public chr7/13, 62,582 common QC-passing sequences

- Parameters: EncoderMix20 2,053,540; published Malinois 4,107,183.
  Approximately half the parameters. This is a two-path, three-view model;
  parameter compression is not a measured latency advantage.
- Mean three-cell MAE: **0.3435240524 vs 0.3454387254**, relative reduction
  **0.5543%**. Paired locus bootstrap candidate-minus-Malinois CI95:
  **[-0.005194754, +0.001310924]**. The interval includes zero.
- K562 MAE: **0.351888012 vs 0.353832878**.
- HepG2 MAE: **0.321594915 vs 0.322733044**.
- SK-N-SH MAE: **0.357089231 vs 0.359750254**.
- Macro RMSE: **0.528100711 vs 0.518728371**; candidate worse in all cells.
- Macro Pearson: **0.877022669 vs 0.883897770**; candidate worse in all cells.
- Macro Spearman: **0.824870709 vs 0.824866686**; effectively equal,
  candidate higher in K562/HepG2 and lower in SK-N-SH.
- Weak-activity MAE: **0.228751626 vs 0.244847797**, candidate better.
- Moderate-activity MAE: **0.356469329 vs 0.341197006**, candidate worse.
- Strong-activity MAE: **0.785324257 vs 0.776521154**, candidate worse.
- Best-cell choice accuracy: **0.635901697 vs 0.640519638**; candidate worse.
- Best-cell mean regret: **0.111125512 vs 0.104383993**; candidate worse.
- Validation-calibrated event Brier: **0.074426413 vs 0.073890615**;
  NLL **0.252182064 vs 0.248435148**; ECE **0.019724549 vs 0.018868777**.
  All three favor Malinois. These probabilities use an external shared
  calibration procedure, not a native probabilistic model head.

Activity strata use maximum observed activity across cells: weak<0.5,
moderate 0.5<=peak<2, strong>=2. Test counts are 32,672/22,069/7,841.
All quantities above list candidate first and Malinois second.
Per-cell event AUROC/AUPRC and all paired intervals are in report.json.

## Validation: original public chr19/21/X, 58,811 sequences

MAE **0.3771747651 vs 0.3818261941**, relative reduction **1.2182%**;
all three cell MAEs improve. RMSE **0.576171171 vs 0.569572996** favors
Malinois. Development validation has been used repeatedly; its improvement
is not independent evidence. Event calibration is fit on validation only;
validation event scores are in-sample, test calibration remains frozen.

## Scope and verification

Both fixed checkpoints were inferred afresh on GPU0, FP32, cuDNN and matmul
TF32 disabled, batch128. Raw sources and cache verified; identical ordered
sequence hashes and targets checked against existing test reference; no
exact sequence overlap with train/validation. Same finite-target and finite
SE<1 filter for all three assays. Fresh Malinois mean prediction drift from
the historical test cache is 0.0001640644; this is not a new checkpoint.

Only the original public Malinois assay dataset was evaluated, with two
chromosome splits and three cell endpoints. This does not benchmark unrelated
MPRA assays or establish superiority across biological datasets. Original
historical private processing/6SD filtering is not reconstructed. Test was
already inspected in earlier project work: exploratory reused public test,
not a new independent holdout. Bootstrap intervals are descriptive and do
not correct for adaptive project history. No weights fitted or selected on
test; no model promotion or public release performed.

Stage completed in **58.639559012 seconds**, cap600 from existing allocation;
remaining **58,138.639954093 seconds**, no new allocation/reset. Parent and
stage receipts plus four prediction file hashes verified. Reused metric and
folded model unit checks: **11 passed**; new launcher passes Ruff.

## Next development decision

Retain this checkpoint as a compact research candidate. Do not tune on these
test labels or promise a universal win. Use training-only diagnostics of
moderate/strong residuals, cell-specific bias and compression distortion;
require gains on a fixed development protocol without sacrificing RMSE and
cell choice. Before a release superiority claim, predeclare an independent,
compatible assay evaluation with a preserved untouched holdout. The current
comparison establishes a compact MAE trade-off, not dominance.

## Reproduction and local artifacts

- Launcher: scripts/benchmark_reg_encoder_mix20_v1.py
- Protocol: docs/Reg_EncoderMix20_Benchmark_Protocol.md
- Config: configs/evaluation/reg_encoder_mix20_benchmark_v1.json
- Candidate: configs/models/reg_lowrank_branch_research_v1.json
- Results: artifacts/reg_encoder_mix20_benchmark_v1/report.json
- Predictions: artifacts/reg_encoder_mix20_benchmark_v1/{validation,test}_{candidate,malinois}.npz
- Receipts: artifacts/reg_encoder_mix20_benchmark_v1/execution/status.json

Launcher refuses overwrite; explicit --resume uses the same stage cap.
Weights/data/predictions remain ignored local-use artifacts. No new external
data or third-party code downloaded and no publication performed.
