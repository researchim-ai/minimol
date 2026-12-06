# Selective low-rate finish from the improved readout (24Nov2026)

Hypothesis: after successful frozen-encoder residual readout training, a SMALL
update to final encoder blocks may help. Prior broad encoder continuation hurt;
this does not establish that any unfreezing will improve quality.

Fixed source: `artifacts/reg_readout_probe_v1/summary/candidate.pt`, SHA
469dbdf1782d2c2d1874272786487bf34b9ea2c7264a078e50b7598be66f5105,
validation0.4005653134, previously inspected public test0.3611443531.
Do not use further test breakdowns to choose recipes. No auxiliary data.

New state-compatible `SelectiveReadout` removes frozen forward's no_grad barrier.
Unit tests require CPU forward agreement within FP32 tolerance2e-6 from identical source weights,
padding invariance and gradients only in declared parameters. Preserve old sources.

Two modes, both1819506parameters and same source weights:
- control: only residual144→384→3 head learns at3e-5;
- tail: same residualLR plus final TWO encoder blocks (original gated last block
  and final inserted multiscale block), attention pool and combine at1e-6.
All other source weights frozen. Original task/scale heads frozen, but primary
mean head remains in the gradient path to trainable encoder features.
All primary modules eval: dropout disabled for BOTH modes; GroupNorm unchanged.
No selective BN updates. Scale output is preserved, no Brier improvement claimed.

AdamW wd.01, FP32 training/validation, clip1, EMA.999, per-update cosine to0,
batch128, same grouped primary shuffle seed11. Prefer four full epochs; cost-only
profile may reduce equal epochs BEFORE trials. All627661train/58811validation.
Full validation each quarter epoch, best EMA selection incl step0. Saved progress
and epoch snapshots are not implicit replay-resumable. No reset on failure.

Selection fixed before runs: control advances only if>=0.5% validation gain over
source, per-cell no>1% regression, descriptive locus-bootstrap delta CI upper<0.
Tail advances only if same source criteria AND >=0.5% better than matched control,
no cell>1%worse than control, paired CI upper<0. Otherwise keep improving control,
if qualified; otherwise NO_GO and preserve source. Do not force tail superiority.

Conditional confirmation: ONLY winner, same source weights but primary shuffle23;
not fresh head/encoder initialization and no new control23. Require same source
margin/cellguard; for tail also beat frozen seed11control by same margin. This is
an order-sensitivity check, not a paired two-seed architecture result. Only fixed
seed11winner then gets ONE known-public test evaluation vs retained source and
publishedMalinois. No testseed23/no choosing best test. Reused validation/test are
not new independent release holdouts. Final comparison reports MAE units explicitly.

Stage `artifacts/reg_selective_finish_v1`, inherits actual3411.779306s remaining
from `reg_readout_confirmation_v1`; newallocation0, GPU0ONLY. Per-job caps profile120,
control850,tail950,selection30,conditionalconfirmation950,conditionalevaluation180.
Cost admission reserves confirmation and comparison. No long sweep/no new raw data.
