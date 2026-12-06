# GrammarReg v1: custom compact candidate

Implemented 18 November 2026. This is an unconfirmed experimental architecture,
not a claim of novelty over all published models or superiority over Malinois.

## Architecture and hypothesis

798,290 total parameters for three assays, hard cap 1,000,000 including heads.
One-hot ACGTN input → 152-channel motif stem → three residual dilated CNN blocks
(dilations 1, 2, 4) → masked adjacent-pair averaging → bidirectional GRU (128 units
per direction) → residual projection and token LayerNorm → eight relative bins
with assay-specific attention → shared projection plus assay embeddings → location
and positive scale. The hypothesis is that explicit ordered context complements
local motifs more effectively than allocating all parameters to convolution depth.
This is a distinct hybrid, built from our own modules, without external model code.

Pair pooling reduces 200 bases to 100 recurrent steps; odd-length tails average
only real bases. Packed recurrence excludes right padding from both directions.
GRU runs in FP32 within otherwise bf16 training. RC is stochastic augmentation in
training only; canonical inference is a single model, not an RC/seed ensemble.
It is not exactly RC invariant. Learned attention/embeddings distinguish assays.

## Implementation and validation

- `src/minimol/models/reg_grammar.py`: architecture.
- `src/minimol/training/reg_grammar_engine.py`: versioned training engine.
- `scripts/train_reg_grammar.py`: provenance-checked array-cache CLI.
- `tests/unit/test_reg_grammar.py`: parameter count, padding/batch invariance with
  a nonzero head, short/odd sequences, invalid masks, gradients, two-epoch training
  and checkpoint model-family identity.
- `artifacts/reg_grammar_preflight_v1/gpu_smoke.json`: synthetic bf16 GPU check,
  explicitly not a quality measurement or runtime admission profile.

Frozen MillionReg/R2 sources and running processes are unchanged. The initial
hybrid uses the same Huber+Brier loss and Brier selection as controls so that loss
changes do not confound architecture comparison. L1+assay-KL is a later ablation.
No data download, external weights, test selection or publication is involved.

## Current execution override

User explicitly prioritized architecture training. Controls were stopped with
checkpoints retained; untrained MillionReg follower was cancelled. Active stage:
`artifacts/reg_grammar_gpu0_v1`. Two real-data profiling epochs precede automatic
admission and fresh 60-epoch training (patience12) on GPU0. Remaining original
allowance: 36,691.1116 seconds, including deduction of the earlier GPU smoke.
The ordering below is historical and superseded by this instruction.

## Previous execution order and accounting

1. Complete currently running canonical/RC R2 controls and already queued
   MillionReg 960,954-parameter experiment; do not replace or duplicate them.
2. Read their actual costs and development results. This hybrid is implemented
   and smoke-tested, but is NOT currently queued for full training.
3. Before its two-epoch real-data profile, subtract all prior R2 costs, child
   MillionReg costs and GPU smoke elapsed time from the original 43,200-second
   allowance. Record a new immutable plan with source hashes, model identity and
   remaining allowance. If insufficient, report NO_GO; do not reset the budget.
4. Reuse strict admission conditions: profile <=600 seconds, peak <20 GiB,
   parameters <=1M, projected 60 epochs with 20% margin <=10,800 seconds, and
   total fits remaining allowance including 300 seconds for reporting.
5. If admitted, fresh seed11, 60 epochs/patience12, same split, optimizer,
   calibration and reporting as R2. Compare both raw MAE and calibrated Brier.
   Assess paired group uncertainty and per-assay regressions. Do not select on
   the previously opened chromosome test or published-author validation.
6. A winning development candidate needs additional seeds and genuinely fresh
   evaluation before a release superiority claim. These also require recorded
   compute allowance. More parameters or more architectural components alone
   do not establish superiority.

The hybrid trades convolution depth for recurrence, so a win cannot isolate
recurrence alone. If it wins, a matched CNN-only depth/width ablation should test
that attribution. If it loses, preserve the result instead of silently tuning on
outer evaluation data. The target remains task-specific: outperform Malinois on
our activity/probability task, not “beat every model” across unrelated tasks.
