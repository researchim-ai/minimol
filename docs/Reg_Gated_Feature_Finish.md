# Compact model: conditional completion and common Malinois comparison

20November2026. The user authorized progressing toward superior quality.
The24epoch feature-transfer run is still active; do not duplicate or stop it.

Queue scripts/follow_reg_feature_finish.py, bounded2700s wait with parent boot/PID
identity checks. Only after verified parent completion, require:

- At least0.5% lower uncalibrated inner Brier than historical random-init GatedReg
  through the same24 supervised epochs.
- Inner macroMAE no worse than the feature candidate at8epochs (0.4063903514).
- Measured projected continuation to60epochs, with35% margin and120s prediction
  allowance, fits7200s and remaining inherited budget including480s reporting.

If the gate fails, record NO_GO and retain artifacts. No speculative next model
is launched. If it passes, copy checkpoint/history and restore full training
state; remove only the24epoch interruption boundary. Keep original60epoch cosine
schedule, patience12, seed11,915375parameters and the existing loss/selection.
No repeated pretraining and no modified frozen trainer. Maximum36 more epochs;
early stopping may finish sooner.

After training, produce paired inner-development comparison with completed
random-init GatedReg using existing locus-group bootstrap. Then compare the
single inner-selected checkpoint with published Malinois using the same existing
512calibration/4096evaluation chromosome benchmark. Fit probability calibration
on its calibration rows only. No checkpoint selection from benchmark results.
The chromosome benchmark is previously inspected author-validation, not fresh
independent test; no release/superiority claim follows from one seed.

The follower inherits parent max_wall_seconds minus actual completed parent
elapsed and post-parent setup. Overlapping waiting is already included in parent
elapsed and is not charged twice. No new budget. Jobs: fit7200s, inner report180s,
common benchmark300s. Stop when the stage finishes; no automatic next experiment.
Out: artifacts/reg_gated_features_finish_v1. All raw artifacts remain local/ignored.
