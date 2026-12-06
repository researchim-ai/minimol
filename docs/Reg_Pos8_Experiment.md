# Eight-bin GatedReg, 19 November 2026

Completed specialist comparison of the previously selected GatedReg loss model:
MAE0.41606946 / common-calibration Brier0.08529159 versus Malinois
MAE0.36734735 / Brier0.07661530 on the same4096 evaluation objects and512 common
calibration objects. Artifact: artifacts/gated_loss_malinois_v1/result.json.
This uses Malinois author-validation chromosomes, not a new independent test.
Weights were selected on inner development; do not use these outer labels to
select new checkpoints/hyperparameters. The benchmark is diagnostic, not release
proof. No publication or new data acquisition occurred.

Next hypothesis was already proposed before this benchmark: positional resolution.
Pos8Reg is the exact six-block144-wide GatedReg with eight rather than four pooling
bins. Its combine layer grows by82944parameters: total998319. Same heads, loss
L1+5assayKL+Brier, canonical orientation, seed11, batch128, AdamW3e-4, cosine60,
patience12, inner splits and Brier selection. Fresh initialization, not fine-tuning.
No extra narrow projection is needed to meet the cap. The larger combine layer
changes capacity as well as resolution; do not claim resolution-only causality.

Tests cover actual short training/checkpoint objective identity and parameter
count; odd short sequences with empty bins; NaN right padding; all finite
gradients with nonzero heads. Runtime still requires real-data2epoch admission.
Stage: artifacts/reg_pos8_gpu0_v1. Deduct full parent loss-stage runtime and reserve
300seconds for specialist benchmark from the inherited remaining allowance.
Reserve prior comparison cost explicitly; new stage includes its own bounded
comparison job. Do not reset original budget. No changes to historical sources.

If admitted: up to60epochs with early stopping. Compare final calibrated Brier,
raw macro/per-assay MAE to completed four-bin loss model, with paired inner-dev
objects and descriptive uncertainty. This is one seed, not Malinois superiority.
Cheap cell specialization and multi-seed confirmation remain future work; avoid
starting an unbounded architecture sweep. If gains remain small, prioritize
compatible functional data/teacher transfer and independent evaluation rather
than claiming architectural complexity alone will close the remaining gap.
