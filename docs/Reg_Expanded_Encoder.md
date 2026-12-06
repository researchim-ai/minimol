# ExpandedReg: controlled expansion of the fitted activity encoder

20 November2026, authorized after compact MAE refinement. Target remains the
same full public Gosai/Malinois split, not the separate SatMut benchmark.

## Evidence and hypothesis

Compact MAE refinement completed: validation0.4173118→0.4151361, public test
0.3741538→0.3738955. Published Malinois on identical62582rows:0.3454403.
Most of the gap remains; more identical small-LR epochs are not supported by
this outcome. Historical width-only1M/2M inner-screen improved Brier about1.6–2.0%,
which is evidence for some capacity benefit, not proof that width alone will
close the present full-split gap. Old GRU/attention/readout experiments were
not convincing; no unbounded architecture sweep is scheduled.

Hypothesis: extend the trained representation with narrow/wide spatial filters
and multiplicative feature interactions, while retaining learned features and
position-sensitive assay readout. This is a custom combination of standard
operations; no novelty or superiority claim is made from its implementation.

## Architecture:1762671 deployment parameters

Start from the compact MAE-refined915375-parameter model. Retain all trained
stem, six Gated CNN blocks,4-bin pooling, location and scale heads. Insert four
new residual blocks after original blocks2,3,5,6. Each block:
masked GroupNorm144 → parallel depthwise k7/k15 at dilation1/2/4/8 → concat288 →
pointwise576 → split288/288 → SiLU(first)*sigmoid(second) → dropout.1 →
pointwise144 → residual addition. Extra847296parameters, total1762671.

The last projection of every extra block starts exactly zero. Therefore initial
FP32 eval equals the actual fitted compact model, including variable-length
masking. This is one expanded encoder and inherited task heads, not an inference
ensemble or distillation of published Malinois predictions. Extra blocks expand
capacity; no claim that the existing encoder lacked full receptive field is made.

## Training and admission

All627661eligible public train rows and full58811validation, unchanged source
hashes/filter/split. No test arrays accepted by training. Parent initialization:
`artifacts/reg_mae_refine_v1/run/candidate.pt`; no newly downloaded data/weights.

One fixed recipe, seed11,16epochs maximum, patience5, batch128, pure raw MAE,
AdamWwd.01, clipping1,bf16, EMA.999 for checkpoint selection. New block LR3e-4,
inherited encoder/location-head LR3e-5. Scale-head weights frozen. Both LR groups
share the same16epoch cosine factor, implemented by optimizer pre/post hooks;
optimizer, EMA, sampler and RNG remain exactly resumable. Two sets of training
weights are temporary; deployment uses only one1762671-parameter EMA network.

Profile is first epoch of that SAME16epoch schedule, not a restarted warm-up.
Admission requires finite validation, profile peak<20GiB, projected15remaining
epochs×measured profile fit×1.2+60seconds <=5400seconds, and enough inherited time
including240seconds for final comparison. No runtime gate relaxation after seeing
results. Profile cap600s; continuation cap5400s; comparison cap240s.

## Evaluation

Checkpoint is selected by full validation EMA MAE. Only >=0.5% improvement over
starting compact validation MAE exports a candidate and reopens known public test;
otherwise NO_GO with test unread. Brier is secondary, calibrated on validation.
Published Malinois predictions reused from verified completed comparison; all
sequence IDs/labels/masks must match the reconstructed public test exactly.
Paired uncertainty uses conservative locus groups. One seed and a previously
inspected public test are insufficient for an independent release claim.

## Execution and accounting

Stage `artifacts/reg_expanded_v1`, GPU0 only, after completed `reg_mae_refine_v1`.
It inherits original parent's remaining allowance minus actual completed elapsed;
no reset or new reservation. Final model/scripts/docs/tests/source weights/data
are frozen by source snapshots and receipts before execution. GPU1 is untouched.
Commands are launched through `scripts/follow_reg_expanded.py`; never duplicate
an existing source_snapshot/coordinator_process. Result is `comparison.json`,
training report, or explicit NO_GO if budget/runtime/validation gates fail.

Meaningful tests cover exact initial function preservation with nonzero trained
heads, nonzero-extension padding invariance, finite gradients into new blocks,
10x LR group ratio, EMA update, exact uninterrupted/resumed weights and refusal of
test arrays. Local real-parent CPU preflight checks initialization and gradients
on measured train sequences. Raw data/weights stay ignored LOCAL_USE artifacts.
