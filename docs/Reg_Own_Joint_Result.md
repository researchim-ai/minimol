# Own jointly trained model: completed negative result

Own model priority is retained. Published Malinois is not a component or
teacher in this run. Own Standard3.703733M and Compact2.053540M remain primary;
Standard is now also packaged into one equivalent self-contained checkpoint.
See docs/OWN_MODELS.md and configs/models/reg_own_priority_v1.json.

## Actual experiment

OwnJointReg3,730,712parameters, two own encoders plus cross-feature fusion.
Started from the preserved own3.70M weights, NOT the failed head or any
foreign-containing/dual-distilled candidate. Legacy transfer lineage remains
disclosed; this is supervised refinement of own checkpoints, not scratch.

All627661train rows x2passes =1,255,322presentations,2454updates atbatch512.
Real measuredL1+.25MSE, no pseudo-targets. EncoderLR3e-6/readout1e-5/fusion1e-4,
AdamW WD.01/cosine/clip1, EMA .999 per128examples scaled by actualbatch,
BF16training/FP32evaluation, cuDNN/matmulTF32off,seed11,GPU0. Both encoder
stems receive finite nonzero gradients and both stems actually change.
Explicit differentiable features and MeanOnlyReadout remove old no_grad
wrappers for this training variant. No stale feature cache. Base eval mode
preserves reporter/RC semantics and BN statistics; head dropout trains.

Source validationMAE **0.3748598348**, macroRMSE **0.5727313948**.
Epoch1MAE0.377025262/RMSE0.574270689; epoch2MAE **0.3777700617**,
RMSE **0.5745706631**. Allpredeclared epochs fail source-relative
MAE>=.25%/RMSE>=.5%improvement and cell/stratumguards. selected_epoch=None.
Status **NO_GO_RESEARCH**, exportrole FAILED_FINAL_EMA. No replacement of
source/primary and no test evaluation of this rejected candidate.

Source-relative descriptive locusMAE CI95:
[0.002012493366123159, 0.0037747366056963974].
Validation has been used adaptively; this is not independent release evidence.

## Software and recovery verification

Four new relevant CPU tests pass. They verify zero-anchor/source equivalence,
frozen-cache prototype semantics, real gradients to both own stems, unused
scalehead excluded from optimization, and self-contained reload without
external reporter constants. All new code passes Ruff. GPU real-gradient
proof: {'base.construct.stem.': 0.2773042041808367, 'base.expanded.primary.encoder.stem.': 0.16550858784466982}.
Actual changedstem-tensor counts: {'base.construct.stem.': 3, 'base.expanded.primary.encoder.stem.': 4}.
Inference buffers byte unchanged, initial source maxdelta
9.53674316e-07, export/native reload maxdelta4.76837158e-07.
Three mixed-length DNA CLI software smoke passed, not biological validation.

Initial artificial unit fixture had a zero output head, therefore stem
gradients were zero. The preliminary run was started before that test was
resolved and explicitly stopped. The fixture was corrected to use a nonzero
readout before requiring nonzero stem gradients; model math did not change.
The initial source fixture is archived with SHA in
artifacts/reg_own_joint_v1/original_unit_fixture.py.txt and aborted_review.json.
Do NOTresume v1: its old test-path hash is intentionally superseded by the
archived original. It is not a completed scientific result.

v2 verifies every original v1input hash with that snapshot substitution,
compares training-function AST and config byteSHA, and resumes the original
optimizer/model/RNG/loader checkpoint with the same identity. Prior updates
are retained; row coverage is exact. It reuses original measured profiles.
The active dataset/architecture/optimizer/horizon were not changed to recover.

Preliminary time charged **67.303728579s**; v2 **738.805682985s**;
cumulative **806.109411564s** under the SAME1800s cap. v2effectivecap
1732.696271421s after subtracting prior time, not a reset. Remaining original
allocation **55611.465489836s**. No new allocation or GPU1. Parent/currentstage
and nestedoutputs verified. No active jobs or automatic further training.

## Product outcome

Own Standard3.70M is exported equivalently to
artifacts/reg_own_standard_export_v1/model.pt. No new quality gain is attributed
to packaging. SHA6bc88d8c0fd0cd7799a02964337a406be8bafd9876f98db969249b5b12012ad0.
It loads with only this own checkpoint and our Python code, no published
model, original component checkpoint or reporter constants file. API andCLI
software parity on3mixed-lengthDNA sequences pass exactly. Compact2.05M was
already self-contained and remains unchanged. Weights/caches remain ignored
LOCAL_USE, no upload/commit/publication. New current post focuses on own
results; the7.81Mforeign-containing mixture remains archived, not a product win.

## Next experiment should add independent own information

The frozen-feature head and joint small-LR refinement both hurt validation.
Repeating that head/LR/epoch family or claiming architectures cannot work is
unsupported. Keep the useful own baseline and stop this refinement branch.

A concrete next direction is a new independent own encoder/expert trained
from scratch on the measured train data, without distillation from the same
source or any published model. Reproduce the successful own ConstructReg2M
training/RC recipe with an independent seed29 before adding more mechanisms;
pin source successful recipe and full optimization horizon first. Profile
before admission; if the entire intended horizon does not fit a bounded cap,
record NOT_ADMITTED instead of labelling a short subset run full training.

For the~4Mquality tier, predeclare a fixed own-only pair: preserved2.05354M
compact + independent<=1.884227M expert =<=3.937767M total. Both networks must
be trained by us; no competitor component. Also assess the independent expert
alone. Fixed pair weights are chosen before development evaluation, no public-
test coefficient sweep. Keep source as fallback and require actual cellwise,
activity-stratum, MAE/RMSE improvement before opening test again. Independence
of representations is a hypothesis to test, not a promised improvement.
A genuinely new own backbone can follow a bounded primary-paper architecture
review, not an unmeasured list of guaranteed changes.

Calibration/OOD diagnosis should accompany new work: the existing own train
subset bias is nearzero while validation predictions underestimate all three
cells. That observation and worsening on fine-tuning motivate checking source/
project/chromosome distributions and out-of-sample meta-training; they do not
prove a unique cause. Do not fit offsets on the already used public test.
An independent compatible assay remains necessary before a strong release
superiority claim.
