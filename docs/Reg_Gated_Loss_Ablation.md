# GatedReg activity-loss experiment

Same915375-parameter GatedReg, canonical orientation, seed11, original splits,
batch128, AdamW3e-4,60epoch cosine budget/patience12. Fresh initialization, not
fine-tuning the previous best checkpoint. Only training objective changes:

`masked_L1 + 5 * KL_cell_mean + masked_event_Brier`.

KL uses log-softmax across assays on complete observed rows; missing-label rows
contribute observed L1/Brier only. It is mean-reduced over assay cells. The existing
helper normalizes by alpha+beta; the trainer multiplies it by6 explicitly to get
the stated coefficients. Brier coefficient remains1. This is inspired by the
Malinois objective, not an exact reproduction of its entire training procedure.
A positive result changes both activity-loss type and its effective gradient
balance; it cannot isolate KL alone.

Selection remains uncalibrated development Brier, as in original GatedReg. This
preserves the checkpoint-selection rule for the first loss ablation; MAE selection
would be a separate experiment. Calibration uses only calibration partition.
Final report compares raw per-assay/macro MAE and calibrated Brier with completed
original GatedReg, verifying same architecture, seed and training budget. Single
seed development comparison, not proof of Malinois superiority.

Code: reg_gated_loss_engine.py, train_reg_gated_loss.py. Metadata records objective
version l1_5kl_brier_v1; historical trainers/sources remain frozen. Five targeted
tests passed: objective math/missing labels and short training/checkpoint identity.

Execution: scripts/follow_reg_gated_loss.py -> artifacts/reg_gated_loss_gpu0_v1.
Wait for current attentionGPU0v2 completion, inherit remaining original allowance,
reserve300seconds for CPU comparison, then real-data2epoch profile, resource
admission and fresh main fit. Failed parent/source check/admission stops queue.
No extra GPU or budget reset. No external test use or new datasets.
Cheap cell branches and8-bin readout are subsequent hypotheses, not included here.
