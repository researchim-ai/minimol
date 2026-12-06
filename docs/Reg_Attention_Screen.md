# Architecture screen: GatedReg / CellReg / AttentionReg

Implemented 18 November 2026. Test hypotheses, not an assertion of superiority.

- GatedReg915375: six CNN blocks, four positional bins, learned channel gates.
- CellReg943983: the same backbone/readout plus rank16 cell adapters in last2blocks.
- AttentionReg823191: first4 GatedReg CNN blocks followed by one pre-LayerNorm
  Transformer block, width144, four heads, FFN288, learned signed relative-distance
  biases (399 offsets), full sequence resolution up to200bp. No external weights.

Width144 preserves the CNN interface rather than introducing proposed128-wide
projections. Last2CNN blocks are replaced, not retained. This is not a matched
parameter/depth causal ablation of attention; a gain means the hybrid recipe wins.
All use canonical orientation, Huber+Brier, seed11, train/dev/calibration groups,
AdamW3e-4, batch128 and a60epoch cosine schedule with patience12. Profile2epochs
is separate from main training. Selection is uncalibrated dev Brier; final report
uses calibration-only fitted temperature. No outer test is consulted.

Attention masking excludes padded keys and zeros padded outputs. Tests exercise
NaN-padded input, batch composition invariance, nonzero output heads, all finite
gradients, gradient flow to relative-distance weights, long-distance input
influence, rejected empty/oversize sequences, strict count, short training and
checkpoint identity. GPU bf16 smoke uses batch128/length200 and three optimizer
steps. It is not a quality estimate. Eleven targeted tests passed across new
attention checks, cell/gated checks and paired-comparison checks.

Execution: existing GatedReg -> CellReg -> AttentionReg, GPU0 only. Each successor
inherits remaining original R2 allowance, subtracts producer wall time and report
reserves; attention also deducts its GPU smoke. No budget reset. Two-epoch profiles
must pass <=600seconds/<20GiB/<=1M and projected full runtime <=10800seconds plus
remaining-stage budget. Admission failure stops that stage; it does not silently
relax the gates. The queue is not a guarantee all three fits will finish in budget.

Attention follower handles an absent CellReg journal while that job is queued.
Outputs: artifacts/reg_attention_gpu0_v1. If all stages complete, bounded CPU
report compares CellReg and AttentionReg against GatedReg using identical objects,
raw per-assay/macro MAE and calibrated Brier, with paired-group descriptive Brier
intervals. The report verifies receipts and data identities. Single-seed results
cannot establish release superiority. Loss/position ablations and three-seed
confirmation are subsequent work, not already running experiments.
