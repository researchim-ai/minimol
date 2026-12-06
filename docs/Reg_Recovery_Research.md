# Research-led recovery after the compressed Basset experiment

23November2026. Goal is better MAE than published Malinois on the same public
activity benchmark, then compact useful models. No architecture guarantees this.
Current best: ExpandedReg1.762671M, validation0.40919360/test0.37061601;
Malinois4.107183M/test0.34544031. All later test comparisons reuse an inspected
public benchmark; an independent release claim needs new confirmation.

## What the literature supports

MPRALegNet (Nature2025), https://doi.org/10.1038/s41586-024-08430-9 , is directly
relevant short-sequence MPRA evidence: staged pooling, expanded feature blocks,
regularization and construct-aware orientation treatment. Its lentiMPRA endpoint,
labels, cell types and folds differ from Gosai; no score transfer or claim that
it already wins our benchmark. Original code https://github.com/autosome-ru/human_legnet .
Our existing HumanLegNet adapter is not an exact author predictor: it substitutes
adaptors and reverses insert orientation; it cannot be promoted as a faithful
Gosai comparator without fixing the construct/task interface.

ConvNova, ICLR2025, https://iclr.cc/virtual/2025/poster/30599 , supports gated/dilated
CNNs on DNA foundation benchmarks, not a guaranteed MPRA recipe. Borzoi and
AlphaGenome long-context results concern different track/variant tasks; they do
not establish that a Transformer will win on our200bp assay under4Mparameters.
CAGI7 conference abstracts/ensembles and five-cell/subsampled transfer-learning
results are not substitutes for a matched three-cell full-data MAE comparison.
Prefer primary papers and author code over model-card summaries; one third-party
Malinois card even calls the original episomal data lentiMPRA.

## Concrete diagnosis, not another blind architecture guess

Spatial-LR ran16epochs with fresh task heads and compressed Basset prior.
Its validation kept improving until epoch15 as LR approached zero; that does
not prove convergence or an architectural ceiling. It also changed loss,
BatchNorm/batch size, augmentation, pretraining and readout relative to ExpandedReg.
The initial post-BN/ReLU feature relativeRMSE51.34% was substantial.

A separately frozen/budgeted GPU diagnostic is completed:
artifacts/reg_failure_audit_v1/report.json. Same deterministic SHA-ordered2048train
and2048validation rows, no test. Spatial-LR: trainMAE0.37069/validation0.46996;
Expanded:0.25361/0.39402 on those SAME subsets. Absolute subset metrics must not
be mixed with full-validation scores. Spatial fits train worse too; this is not
solely a validation-domain overfit explanation. Train-only BN recalibration:
0.37155/0.47020, effectively no recovery. It is diagnostic, not a new promoted model.
Source weights, code and output receipts are verified; diagnostic charged6.1719s
from inherited allowance. No test labels or new wet-lab measurements were used.

## Selected candidate: CommonContrastReg3.901280M

Keep every Basset conv1..3 and linear1/shared-normalization tensor intact,
3567900pretrained parameters. No rank truncation. The new architecture keeps
600bp actual-insert constructs, progressive pooling and2600→1000shared features.
Replace the task decoder with:
- common activity:1000→128→1, BN/SiLU/dropout.2;
- three cell-specific paths:1000→64→64→1, SiLU/dropout.2;
- output = common + cell - mean(cell), so cell contrasts sum to zero.
Total3901280parameters, below Malinois4107183. This is a custom multitask decoder
on an adapted Basset backbone, not an entirely novel architecture or evidence of
quality from parameter count. Heads start from train-only cell means. Published
Malinois MPRA-trained tensors/predictions are not the initializer or training truth.
Original Basset proxy-pretraining exposure is not fully reconstructed; prior
LOCAL_USE/licensing limitations remain. Parent/model code/data remain ignored.

CPU tests confirm EXACT pretrained shared-feature equality before new fitting,
unlike the truncated model. This preserves the chosen prior, not future accuracy.

## Fixed training and success criteria

Same627661train/58811validation and all-assay finiteSE<1filter; no new train subset,
no lenti/Gosai target mixing or invented biological labels. Seed11,trueBNbatch256,
32epochs maximum/patience5, normalized(L1+5assayKL)/6, no Brier auxiliary/EMA,
AdamWwd.000343821. Pretrained maximumLR1e-4,new decoder1e-3; one-epoch warmup
from.1× to1× and cosine32. Exact optimizer step counter and LR group ratios are
checkpointed; resume preserves optimizer/RNG/BatchNorm/shuffle/counter.
Full-constructRC stochastic during training; average two orientations for eval.
This recipe bundle does not isolate decoder effects causally.

Profile1epoch of SAME32schedule, then measured runtime/memory gate. Remaining31
fit time×1.2 +60s must be<=2400s and fit inherited allowance with240s evaluation
reserve. Peak<20GiB. No quality-based stopping at one epoch and no schedule reset.
Failure records NO_GO; current best stays available. More time is not silently
allocated. At finish, candidate needs>=0.5%full-validation improvement over
0.409193596 before public test is opened. Test uses exact frozen Malinois rows/
labels/masks and published predictions, per-cell MAE, Brier validation calibration,
paired locus uncertainty. Even a lower one-seed point MAE is not a broad SOTA claim.

## Execution

New stage artifacts/reg_common_contrast_v1, GPU0 only. Diagnostic ancestor
reg_failure_audit_v1 leaves2977.342116s before new queue overhead. No original R2
budget reset, no parallel new model sweep. Files reg_common_contrast.py,
reg_common_contrast_engine.py and train/admit/evaluate/run_reg_common_contrast.py.
Tests cover exact prior features, common/contrast identity, nonzero-head padding,
finite gradients, true raw supervision, LR warmup/ratio, exact resume including
step counter, and test remaining unopened on failed validation gate.

If it loses, use actual train/validation curves and remaining budget to decide
whether optimization is incomplete or generalization is weak. Next structural
family would be a construct-aware staged EfficientNet/LegNet with explicit
orientation handling and assay head, not the old insert-flipping adapter. It
requires independent pretraining/recipe and a new bounded plan. No promise that
adding attention, motifs, SSMs or parameters alone closes the quality gap.
