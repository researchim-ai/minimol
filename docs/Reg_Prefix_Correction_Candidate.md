# Compact two-path correction candidate

CPU architecture implementation: `src/minimol/models/construct_prefix.py`.
This document describes an untrained structural candidate, not a quality result.

Retain the best fitted ConstructReg base and freeze it. Copy the trained stem,
first GatedBlock and attention pooling from the Expanded participant of our own
ensemble. Preserve four positional bins of these early features (576dimensions),
then learn a576→32→3 residual correction with zero-initialized output. No deep
donor backbone/head or teacher ensemble is required at inference. This is a
two-path adapted architecture, not a claim to have invented motif learning.

Exact deployment count:1,884,227base +154,806donor-prefix/corrector =**2,039,033**,
including all frozen inference weights. Only18,563corrector parameters train in
the first diagnostic. It fits half-Malinois cap2,053,591; unchanged base uses its
two RC views, prefix uses native insert orientation as the donor. Parameter
reduction is not a measured latency benefit.

With output initialized tozero, prediction equals the chosen base exactly.
Training mode keeps all frozen backbone normalization/dropout in eval. No
forgetting of base weights is possible in this diagnostic. The donor has early
motifs actually learned on the task, unlike a fresh identity gate; whether they
encode enough of the ensemble's complementary signal is the hypothesis.

CPU checks cover exact parent preservation, full parameter count, finite
variable-length bins, no updates to frozen parts, cached-feature and state reload
parity. Next possible experiment, only after reviewing the neighbourhood pilot:
cache base predictions and donor-prefix train/validation features, fit a single
fixed correction to own-ensemble mean with clean measured anchor, and verify
end-to-end export. Full train library, no held-label training or test selection.
Frozen features make this much cheaper than repeatedly fine-tuning the backbone.
Do not call this model trained or superior until that experiment completes.

Executable diagnostic now available: `scripts/run_construct_prefix.py`, config
`configs/evaluation/reg_construct_prefix_v1.json`. It requires a reviewed completed
NO_GO neighbourhood pilot before starting, deducts its actual runtime from the
same shared1200s allowance, and refuses a fresh budget. Remaining cap after
neighbourhood716.137830826s is483.862169174s, including profile/features/fit/export.
Real full-forward profile must admit all627661train+58811validation feature rows
with30%margin+80s. Then20fixed head epochs, batch8192, AdamW3e-4/.01/cosine, seed11.
No backbone update, no additional mutant-target generation or test reads.
Train MSE to cached own-ensemble mean +.1measuredHuber, same measured assay units.
Source is previous best weakKD1.884M (c7abdf6c…), donor is pinned Expanded prefix.
Best includes zero-correction parent. Gate compares against both parent and new
neighbourhood MAE with>=.25%gain, locusCI and per-cell/stratum nonregression.
Raw features remain in GPU memory; no multi-GB feature tables enter repository.
Save full model and verify reloaded full-validation inference against cached fit.
This short diagnostic is deliberately non-resumable: partial run is preserved and
not silently restarted; wallcut does not count as a full architecture verdict.
