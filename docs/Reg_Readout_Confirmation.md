# Summary-head refinement confirmation (24Nov2026)

Primary positional-compression hypothesis failed: frozen576-bin residual did not
beat the near-matched144-summary residual. Preserve `reg_readout_probe_v1` NO_GO.
However the summary CONTROL itself improved validation to0.4005653 (source0.4085693),
with all3cells improved. This is a SECONDARY finding, not success of the original
positional hypothesis. It needs replication before further advancement.

Freeze recipe BEFORE confirmation: same sourceHPO encoder/heads, frozen eval;
summary144→384→3 zero-output residual, same16epochs/cosine/AdamW3e-4/wd.01/batch128,
rawMAE/clip1. Only head initialization and shuffle seed change11→23. No full-model
seed23 retraining claimed. Practical gate eachseed>=0.5% vs source, no cell>1%worse.
Paired seed refers to head refinement seeds only; there is one shared encoder.

If both qualify, FIXED seed11summary checkpoint gets ONE known-public test evaluation;
seed23 is NOT tested or selected by test. Also score the frozen source as a fixed
reference to attribute gain, and compare with already frozen publishedMalinois
predictions on matching62582test rows. Verify sequence IDs/labels/masks/sources.
No architecture/temperature/calibration chosen on test. This holdout was previously
inspected in the project, so no independent release confirmation claimed.

Stage `artifacts/reg_readout_confirmation_v1`, GPU0only, inherits ACTUAL unused time
from readout-probe stage, newallocation0. Confirmation cap400s, conditionaltest300s.
No automatic retry or resetting budgets; preserve all immutable parent receipts.
No raw data/weights published. Intermediate train-feature cache onlyGPU RAM.
