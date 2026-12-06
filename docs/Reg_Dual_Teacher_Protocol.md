# Fixed dual-teacher encoder adaptation

Motivation: compact EncoderMix20 inherits the own ensemble's weaker RMSE,
moderate-activity error and cell choice. Pure own-teacher reconstruction
cannot be assumed to solve this. Test results motivate the development
question, but test arrays/predictions/labels are not read or fitted here.

One recipe, declared before training: target is fixed arithmetic mean of
own full ensemble and verified published Malinois point predictions. No
label-conditioned teacher gating or alpha search. Both teachers have prior
training exposure to this train split; train/probe diagnostics are not
independent generalization estimates. Malinois-derived training dependency
must be disclosed; this is not independently trained from scratch.
Malinois weights/code already local and pinned, no new data import.

Source EncoderMix20 unchanged size 2,053,540. Update only existing factorized
mix and output affines of expanded encoder block4, including biases. Freeze
both prefixes simultaneously; freeze all construct, encoder prefix,
subsequent blocks, pooling and readout. No new inference module or parameters.
Cached activations recompute nonlinear gating and full remaining encoder;
FP32, eval/dropout off, both TF32 flags off, no BN-statistics updates.
Cache GPU RAM only, no DNA/features persisted to disk.

32768 existing deterministic sequence-hash-ordered train repair rows and
2048 disjoint train probe, no overlap calibration/probe. Seed11,16 passes,
AdamW LR1e-4 cosine to0, WD0, clip1. Profile256/512/1024 with disposable
copies, choose fastest under20GiB peak that admits the entire horizon plus
validation/receipts within cap600 from existing allocation. If not admitted,
record NOT_ADMITTED; never silently shorten horizon. Select checkpoint by
train-probe MSE to fixed dual teacher, including epoch0. No label gradients.

Record train/probe source, both teachers and fixed mixture MAE/RMSE/strata/
correlations before fitting, plus source-teacher distortion. This diagnosis
does not select targets or tune weights. Full validation is evaluated once
at the end, compared with frozen source, published Malinois and own teacher.
Validation teacher-mixture score is descriptive post-fit target ceiling;
not a deployed ensemble, parameter accounting or test benchmark.

Quality advancement gate (research only): completedfit/bestepoch>0,
source-relative MAE gain>=0.25%, RMSE gain>=0.5%, all three cell MAE and
weak/moderate/strong MAE no more than0.5% worse than source. Report all
outcomes including gate failures; preserve source and primary manifests.
No test access, publication, or automatic further sweep/long run.

Require source vs feature-cache parity and final checkpoint reload parity
on variable-length real train DNA, max absolute error<1e-4; all frozen state
byte unchanged, parameter cap satisfied. Unit tests cover fixed detached
teacher targets, simultaneous two-affine gradients and frozen-prefix safety;
existing branch tests cover padding/cache semantics. Report stage receipts
and nested output hashes. Do not count train-probe fit gains as biology.
