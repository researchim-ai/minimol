# Следующая архитектура после ExpandedReg: сохранить сильные признаки, сжать readout

20Nov2026. Research decision, not a new GPU launch. Current full-public benchmark:
compact915375 MAE0.37389547, expanded1762671 MAE0.37061601,
published Malinois4107183 MAE0.34544031 on62582common test sequences.
Expansion gave0.877%test MAE improvement for92.56%more parameters. It did not
close the gap. Another6.79%reduction of current MAE is needed.

## What the experiment establishes

Zero-residual expansion retained the existing learned representation/readout and
changed both capacity and optimization. It is evidence of weak gain for this
particular warm-started recipe; it does not rule out all CNNs, all multiscale
filters, or training a staged model from a different initialization.
Do not run a new layer/width sweep merely because the last model lost.

## Concrete structural differences

Existing Gated encoder: k7stem,144channels,6dilated blocks,4-bin attention summary
576→144, common small hidden head with assay embeddings. Every new residual
expansion still passes through that same144-dimensional representation.

Verified Malinois: k19/11/7 motif convolutions300/200/200, progressive pooling,
2600flattened features→1000shared features→three independent140-wide branches.
BatchNorm, Basset initialization,600bp full construct and full-construct RC
averaging differ from our insert-only GroupNorm pathway. Constant flanks supply
no extra sequence-specific genomic information; their value would be boundary
handling and construct/RC consistency. No single difference has been established
as the cause of the gap. GroupNorm may influence motif-amplitude/count encoding,
but claiming it destroys all motif-count information would be unsupported.

## Research sources and what they support

- Malinois: https://doi.org/10.1038/s41586-024-08070-z . Local checkpoint audit
  artifacts/reg_recipe_audit_v1/audit.json provides exact model/optimizer fields;
  historical architecture experiment used inner subsets, not current full train.
- MPRALegNet: https://doi.org/10.1038/s41586-024-08430-9 . Methods report staged
  pooling, assay-specific kernel/receptive-field choices, regularization and
  orientation/full-RC evaluation. It supports task-specific CNN design, not a
  claim it already beats Malinois on our data. Published lentiMPRA labels and
  plasmid Gosai labels are different tasks and must not be pooled blindly.
- ConvNova, ICLR2025: https://iclr.cc/virtual/2025/poster/30599 . Dilated/gated
  CNNs compete on DNA foundation benchmarks. These are not our activity benchmark;
  this does not validate copying its blocks or prove superiority here.
- Borzoi: https://doi.org/10.1038/s41588-024-02053-6 . RNA coverage/long genomic
  context is a different problem; huge-context Transformer performance is not a
  reason by itself to add attention to a200bp reporter predictor.

## Preferred concrete candidate: BassetSpatial-LR128 (hypothesis)

Preserve the verified Basset convolution stack300/200/200 and BatchNorm directly,
rather than compressing its representation into the current144-channel encoder.
Keep the full13×200spatial map and1000-dimensional shared feature basis, plus
independent per-assay branches. Replace only the expensive2600→1000linear map
with2600→128→1000, no nonlinearity between factors; external normalization and
nonlinearity stay where they were. Initialize factors from the Basset parent's
rank128SVD. Initialize task branches fresh; never import published Malinois MPRA
head/shared fine-tuned weights or use its predictions as experimental truth.
Full construct600bp and full-construct RC are retained with the existing verified
actual-length constructor. This is an adapted Basset/Malinois-family architecture,
not a wholly novel architecture; state that honestly in any future release.

Exact parameter arithmetic:
4107183 − (2600×1000+1000) + (2600×128+128×1000+1000) =1967983.
About2.09×smaller than published Malinois, but potentially slower than our current
insert-only model due to600bp and two inference orientations; measure both costs.

## CPU checks already performed; no accuracy inferred

Actual Basset parent linear1 weight shape1000×2600. Rank128retains72.4249%of
squared Frobenius weight norm; rank64retains62.1649%, rank96retains68.1325%.
This is not72%of predictive quality and not proof that initialization survives
compression. Source artifacts/reg_next_architecture_audit_v1/linear_spectrum.json.

A spatially shared channel compression200→32would yield1929583params, but only
62.2114%of the same weight norm retained; reject it as first choice on this
label-free reconstruction criterion. Channel64yields2351983params/76.3718%; keep
as a later fallback if <=2Mproves too aggressive, not an additional automatic run.
Artifact channel_spectrum.json. Spectrum uses only pretraining weights, no
validation/test labels. All parent exposure/LOCAL_USE limitations still apply.

## Executable sequence for the next agent

1. Implement a local factorized linear module and AuthorFresh-derived wrapper.
   Copy only verified parent conv1..3/linear1norm/bias; reconstruct factored linear1
   from parent SVD, excluding all parent/published task-head weights. Check exact
   parameter count1967983, all transfer keys and head freshness.
2. Tests: full-rank toy factorization reproduces original linear map including
   bias; rank128actual reconstruction error agrees with spectrum; all outputs and
   gradients finite; variable-length full600construct and RC match existing
   wrapper; no padded insert/short-tail corruption. Artifact metadata records
   architecture provenance, rank and exact source checksums.
3. Train-only preflight: measure parent-vs-compressed shared-feature error before
   MPRA fitting. This may reveal destructive initialization; weight energy alone
   is insufficient. No test access or teacher-prediction biological labels.
4. Fix one recipe and loss before GPU profiling. Use whole public train627661,
   val58811, same QC. Initial preference normalized L1+5assayKL, no auxiliary
   Brier; validation macroMAE selection. This changes a recipe bundle relative to
   ExpandedReg, so do not attribute any gain solely to architecture. Train-only
   active duplication, if used, must be explicitly predeclared and counted in
   epoch/runtime; do not silently mix the reweighted and original distributions.
   True BatchNorm batch size matters; accumulation is not equivalent to a larger
   BN batch. Exact historical MPRA_ALL_v3/optimizer recipe is not reconstructed.
5. First profile onGPU0, one epoch of the SAME declared continuation schedule,
   recording actual batch size, optimization steps, memory, throughput and full
   validation MAE. Never promise an8epoch diagnostic is a fully trained model.
   Runtime admission must project the entire remaining schedule with margin and
   reserve final evaluation; if it does not fit, preserve NO_GO instead of
   changing schedule after profiling or resetting the budget.
6. Full train only if admitted. Compare validation against current0.40919360,
   not only the older compact0.41513612. Candidate must improve current best
   validation by>=0.5%before another public-test evaluation. Test remains known
   development/replication data, not a fresh independent release holdout.
7. Report MAE/Brier/per-cell performance, total parameters, two-orientation
   inference latency and actual training cost. If validation loses, preserve
   outcome and revisit direct-pretraining reconstruction/normalization/input
   differences, not an endless Transformer/Mamba/module sweep. A real superiority
   claim needs multiple seeds and independent confirmation beyond this old test.

## Budget and status

ExpandedReg completed and receipts verify. Remaining inherited original R2
allowance3627.906315seconds; no new GPU job or budget reset in this research turn.
A full60epoch new model is not authorized by that remaining time automatically.
Preparation and bounded profiling are next; a future execution plan must charge
actual costs and record which complete schedule fits, or return NO_GO.
No raw data, weights or external model source code were added to tracked files.
