# Full uncached encoder-tail distillation: one capacity fallback

The two-affine recipe reg_dual_teacher_v1 failed validation: MAE0.379219357,
RMSE0.579225182 vs source0.377174765/0.576171171. Reject, no source replacement.
The fixed dual teacher itself has validation MAE0.360920732/RMSE0.545362826;
this suggests testing whether the two-affine-only function family was too
restrictive. That ceiling is development evidence, not independent proof.
This is one explicitly bounded fallback under the user's maximal improvement
request, not a rank/LR/teacher-alpha sweep or continuation of failed weights.

Start again from frozen EncoderMix20, not from failed candidate. Exactly the
same train/probe selection, target, epochs16, LR1e-4 cosine, seed11 and AdamW
WD0/clip1 as docs/Reg_Dual_Teacher_Protocol.md. Parameter count unchanged.
Only changed factor: allow gradients in cached block4 mix/output, every
subsequent encoder block, pooling/combine and expanded primary/residual heads.
Cached block4 norm/narrow/wide, earlier blocks and entire construct remain
frozen. Eval/dropoutoff throughout, FP32 both TF32 flags off. All cached
inputs therefore remain valid; full suffix is recomputed per step.

Profiles256/512/1024 under20GiB peak, fastest admitted full horizon +100s
reserve, cap600 from original allocation. No shortened horizon. Epoch0 and
train-probe teacher MSE checkpoint selection. Teacher trained-on-train
exposure disclosed; no experimental labels in gradients, no test label
parsing or inference. Ancestry receipt hashing is allowed and may include
previous benchmark files; no new model decisions from their test contents.
Same gates: source MAE gain>=0.25%, source RMSE gain>=0.5%, per-cell and
weak/moderate/strong MAE regressions<=0.5%. Gates unchanged after prior failure.
No automatic follow-on/sweep or publication. Preserve all old manifests.

Require initial feature-cache/full-DNA parity, final reload/full-DNA parity
max<1e-4, every frozen state byte unchanged and actual parameter count below
2,053,591. Cache remains GPU RAM only. Report all validation metrics, own and
Malinois references, descriptive paired intervals, trainable parameter scope,
source hash, output hashes, stage receipts and real cumulative cost.
