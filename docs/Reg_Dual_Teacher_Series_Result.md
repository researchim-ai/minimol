# Dual-teacher distillation: three completed recipes rejected

No improved compact checkpoint was obtained. Preserve EncoderMix20 and all prior primary manifests.
All metrics below use the same 58,811 validation sequences and the same frozen source. No new test inference or test-label parsing occurred in the training workers; ancestry receipt hashing includes existing benchmark files.

Source: 2,053,540 parameters, MAE 0.3771747651, macro RMSE 0.5761711708.

## Completed runs

### reg_dual_teacher_v1

Status **NO_GO_RESEARCH**. MAE **0.3792193569**, RMSE **0.5792251820**.
Trainable parameters 21,456; total 2,053,540; batch 1024; 512 steps; selected train-probe epoch 16.
Weak/moderate/strong MAE: 0.24721373 / 0.35412732 / 0.77619190.
Train-probe dual-teacher MSE 0.016933283 -> 0.014620584; validation dual-teacher MSE 0.030801391.
Source-relative paired locus MAE CI95: [0.0013112088223624415, 0.0027621630081711935]. Descriptive, no adaptive-search correction.
Stage elapsed 146.917840s. Max reload/full-DNA cache error 2.38e-06; 213 frozen state tensors byte-verified.
All three quality gates failed: MAE improvement, RMSE improvement and subgroup nonregression. Completion gate passed.

### reg_dual_tail_v1

Status **NO_GO_RESEARCH**. MAE **0.3797088716**, RMSE **0.5796199006**.
Trainable parameters 552,299; total 2,053,540; batch 1024; 512 steps; selected train-probe epoch 10.
Weak/moderate/strong MAE: 0.24781432 / 0.35336513 / 0.77894274.
Train-probe dual-teacher MSE 0.016933283 -> 0.013780100; validation dual-teacher MSE 0.029481549.
Source-relative paired locus MAE CI95: [0.0017031932544143008, 0.0033597306428113584]. Descriptive, no adaptive-search correction.
Stage elapsed 164.843256s. Max reload/full-DNA cache error 1.91e-06; 138 frozen state tensors byte-verified.
All three quality gates failed: MAE improvement, RMSE improvement and subgroup nonregression. Completion gate passed.

### reg_dual_joint_v1

Status **NO_GO_RESEARCH**. MAE **0.3797451611**, RMSE **0.5786913751**.
Trainable parameters 755,758; total 2,053,540; batch 512; 1024 steps; selected train-probe epoch 6.
Weak/moderate/strong MAE: 0.24943236 / 0.35317447 / 0.77529816.
Train-probe dual-teacher MSE 0.016933281 -> 0.013493049; validation dual-teacher MSE 0.029062238.
Source-relative paired locus MAE CI95: [0.0016946961036345477, 0.0034352816031316766]. Descriptive, no adaptive-search correction.
Stage elapsed 178.159964s. Max reload/full-DNA cache error 2.03e-06; 109 frozen state tensors byte-verified.
All three quality gates failed: MAE improvement, RMSE improvement and subgroup nonregression. Completion gate passed.

## What was learned

The fixed arithmetic mean of the own ensemble and published Malinois has development MAE **0.3609207321**, macro RMSE **0.5453628262**. It is a **7,810,916-parameter teacher combination with five forward views**, not the compact deployed model. It includes Malinois itself and is not an independent-from-scratch competitor. The own validation teacher cache uses its historical FP32 backend settings; this is a descriptive target reference, not a fresh equal-runtime benchmark.

The compact source has validation teacher-MSE 0.034050491. All three candidates reduce teacher reconstruction error, but increase true-assay MAE and RMSE. Thus reconstruction loss improvement did not establish biological quality improvement, even when 755,758 existing parameters were allowed to adapt. Moderate-activity MAE improves while weak and strong deteriorate. This does not prove that capacity, coverage, objective, or frozen prefix is the sole cause.

Each adaptation used 32,768 training sequences, 2,048 disjoint training-probe sequences and 16 repeated passes; it did not perform 16 epochs over the full 627,661-row train split. The source and teachers retain their earlier training lineage. Training-probe teacher predictions are not independent generalization estimates: teachers were already exposed to training data.

## Fixed protocol and verification

One fixed50/50 target, seed11, LR1e-4 cosine, AdamW WD0, clip1, FP32 with cuDNN/matmul TF32 off. GPU0 only. Experimental labels did not enter gradients. Profiles256/512/1024 choose fastest under20GiB and admit full horizon. Feature caches remained GPU RAM only; saved diagnosis files contain predictions/identities, not cached biological feature tensors. Parameter count did not grow.

Quality gates were fixed before fitting and never relaxed: source MAE gain>=0.25%, source RMSE gain>=0.5%, and all three cell/weak/moderate/strong MAE regressions<=0.5%. Both initial and post-update full-DNA/cache parity passed. All parent/stage receipts and nested output hashes verified. 20 CPU tests and Ruff passed. Actual three-stage cumulative cost **489.921059s**, original allocation remaining **57648.718895s**; caps600 each, no allocation reset.

Original checkpoint ce097f1c9be009fc109e1a296c1810236200503ef4f284a92995f384d6010cb3 is byte unchanged. No primary manifest replacement, new public-test score, download, publication or automatic next training run. All weights, prediction arrays and reports remain ignored local-use artifacts.

## Next experiment specification: full-data, trainable encoders

1. Pin the full public train cache, both teachers and source identities. Cache only fixed teacher Nx3 predictions for the complete training source, preserving sequence hashes/order and scaler/raw-log2FC semantics. Do not use validation/test predictions as training targets. Keep targets in ignored artifacts, no new raw dataset import.
2. Start from the preserved EncoderMix20. Change to actual end-to-end encoder adaptation, including construct convolution features. Reuse the same fixed teacher target first, so target mixing is not swept. Do not reuse frozen-prefix feature caches after unfreezing those prefixes; compute ordinary DNA forwards and gradients. Parameter cap remains2,053,591.
3. Profile complete teacher generation and training batches on GPU0 before admitting the run. Fit a fixed full-data horizon with a bounded wall cap charged to the remaining original allowance; do not call repeated subset passes full epochs. Predeclare the train-probe exclusion/selection rule or use a fixed final epoch; a probe included in student updates is not held out. BF16 training, if used, requires finite-gradient and FP32 inference checks; no inference TF32 drift treated as quality improvement.
4. Evaluate full validation once after the frozen recipe. Keep the same MAE/RMSE/subgroup gates; preserve epoch0 as fallback. Export a self-contained candidate and verify all inference paths only if there is an actual improvement. A new test report may follow a frozen validation-selected candidate; never select alpha, architecture or checkpoint on test.

This next run is specified, not implemented or started by this series. Its success is not guaranteed. Fresh compatible external holdout remains necessary for release-level superiority after adaptive public-test history.

## Reproduction

- scripts/run_reg_dual_teacher_v1.py; configs/evaluation/reg_dual_teacher_v1.json; docs/Reg_Dual_Teacher_Protocol.md
- scripts/run_reg_dual_tail_v1.py; configs/evaluation/reg_dual_tail_v1.json; docs/Reg_Dual_Tail_Protocol.md
- scripts/run_reg_dual_joint_v1.py; configs/evaluation/reg_dual_joint_v1.json; docs/Reg_Dual_Joint_Protocol.md
- artifacts/reg_dual_teacher_series_v1/verified_summary.json aggregates verified receipts and metrics.
- Each stage contains immutable report.json, execution_plan.json, execution/status.json, candidate.pt and validation_predictions.npz.
- Explicit --resume preserves the existing stage cap. A completed run must not be overwritten.
