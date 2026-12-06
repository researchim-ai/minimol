# Compact GatedReg feature-transfer continuation

20 November2026. The user requested further work after the bounded feature-transfer
experiment. Its completed8epoch rung achieved inner uncalibrated Brier0.0873720720
versus0.0889514759 for random initialization at the same supervised rung:
1.7756% lower. Inner calibrated Brier0.0870402232; macroMAE0.4063903514.
Pretraining used two train-only feature epochs, adding compute. Single seed11;
no independent superiority claim. Parent artifacts: reg_gated_features_v1.

Continue a preserved copy of last/best checkpoints and history from8epochs,
33400updates to24epochs, keeping the original60epoch cosine schedule, optimizer,
RNG, loader state, L1+5assayKL+Brier objective, batch128 and Brier selection.
No new pretraining or architecture change. Deployment remains915375parameters.
Parent encoder initialization stays source-frozen at its original path.

The original R2 allowance carries forward:14896.343855−1043.275316 =
13853.068539seconds. Previous8epoch fit wall792.766759s projects2140.47s for
16additional epochs with35% margin. Fit cap2400s; report cap180s.
Check forecast/admission before launching; do not reset budget or queue60epochs.

New stage: artifacts/reg_gated_features_rung24_v1 onGPU0. Versioned report
scripts/report_reg_feature_rung.py validates receipts and compares historical
random-init GatedReg through the same24 supervised epochs (best uncalibrated
Brier0.0845236257 at22). It reports current inner MAE and calibrated Brier.
No official validation/test access. Retain original8epoch artifacts unchanged.
After24epochs assess whether the initialization benefit persists before promotion.
