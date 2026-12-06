# Own model priority and cross-feature experiment

User objective: improve **our own models**. The7.81M mixture includes Malinois
and is an archived comparison only; never describe its4.74%gain as our compact
model's result. Current catalog: configs/models/reg_own_priority_v1.json.

## Retained own models

-2,053,540parameters: EncoderMix20, configs/models/reg_lowrank_branch_research_v1.json.
-3,703,733parameters: two own encoders, configs/models/reg_ensemble_research_v1.json.
-No published Malinois network/checkpoint needed in either inference graph.
-Prior feature-transfer/training history remains disclosed; these are not
 new clean-scratch experiments. The rejected dual-teacher candidates are not
 permitted new own-model initializations.

Existing own3.70M public-test MAE0.340572542 vs published0.345440307 (-1.4091%),
RMSE0.523752195 vs0.518727846 (worse), params9.823%lower. This is a reused public
benchmark, not an independent release holdout or universal quality victory.

## One own architecture actually implemented and trained

OwnFusionReg: frozen own384Dconstruct projection averaged over two whole-
construct views +144Dexpanded summary. LayerNorm/separate32Dprojections,
u/v/u*v/abs(u-v) cross-features, own predictions/differences,64Dreadout,
bounded .25*tanh correction, zero initialization.3,730,712totalparameters;
26,979trainable fusion weights, no foreign network or target.3forwardviews.

Full627,661 measured train rows x20passes =12,553,220presentations;780updates
at batch16,384. AdamW LR3e-4cosine/WD.01,clip1,head dropout.1. Loss trueL1
+.25MSE+.05residual energy. Validation0/5/10/15/20 fixed beforehand. Frozen
feature cache GPU RAM only; no features/DNA copied to disk. Encoders were
explicitly frozen in this experiment, not silently described as jointly trained.

Result **NO_GO_RESEARCH**. Source validation MAE0.3748598353,
RMSE0.5727313967; final candidate MAE0.3768821838,
RMSE0.5736007127. Epoch5/10/15/20 all fail unchanged
MAE>=.25%/RMSE>=.5%improvement plus cell/stratumguards. No eligible checkpoint;
selected_epoch=null. The exported file is explicitly FAILED_FINAL_CANDIDATE,
not a new recommended model or a zero-epoch fake improvement. No test access.

Source-relative MAE descriptive locusCI95:
[0.0012451804580760873, 0.002793127343475874].
Not corrected for adaptive validation history. No inference of failed candidate
on test; no source/primary replacement or post superiority claim.

## Verification and reproduction

- Three new CPU tests pass: exact zero-anchor parity, mixed73..200bp cache/native
  parity after updates, gradients reaching both fusion projections while base
  remains byte unchanged, self-contained reload without reporter constants,
  SHA rejection and measured-label objective validation.
- Native/cache maxdelta 7.15255737e-07; checkpoint reload 0.
- Standalone JSONL CLI smoke with3mixed-lengthDNA rows passed. This is software
  verification, not biological validation; CLI file retains failed-role metadata.
- Ruff passes all new sources. Parent/stage/nestedoutput hashes verified.
- ActualGPU0stage231.244413s, cap600, remainingoriginal56417.574901s.
  No allocation reset/newallocation/GPU1/active jobs/automaticfollowon.

Code: src/minimol/models/reg_own_fusion.py,
src/minimol/reg_own_fusion_runtime.py,
src/minimol/training/reg_own_fusion_fit.py,
scripts/run_reg_own_fusion_v1.py,
scripts/predict_reg_own_fusion.py.
Protocol/config: docs/Reg_Own_Fusion_Protocol.md,
configs/evaluation/reg_own_fusion_v1.json.
Full report: artifacts/reg_own_fusion_v1/report.json.
Audit summary: artifacts/reg_own_fusion_review_v1/verified_summary.json.
The single-file export contains both own backbones and head; no original source
component/teacher checkpoint or external flanks file is required at inference.

## Next execution direction

1. Keep own2.05M/3.70M immutable as starting points; published Malinois is an
   external evaluation baseline only. Define quality targets explicitly: retain
   our lower MAE while closing moderate-activity and RMSE gaps. Do not optimize
   architecture, offsets or mix weights against the reused public test.
2. Stop this frozen-feature readout family: none of the predefined epochs
   improves source MAE or RMSE. Another head-only width/LR/epoch sweep has no
   support from this result. This does not prove own encoder architecture is
   fundamentally incapable.
3. Next candidate should jointly learn own encoder representations with true
   labels, not reuse stale cached activations after unfreezing. ResidualReadout
   currently wraps encoder execution in no_grad: replace its training wrapper
   explicitly and verify nonzero encoder gradients. Preserve eval reporter/RC
   semantics deliberately; do not mistake requires_grad alone for trainability.
4. Predeclare one full-data objective/optimization horizon and parameter cap
   around4M; profile full forward/backward before admitting a boundedGPU0run.
   Keep source as fallback and select on validation only with all cell/stratum
   guards. If training uses prior transfer, record it; do not claim scratch.
5. Once an own standard model improves, develop a2Mstudent using own-only
   teachers or direct supervision. The prior Malinois-containing mixture is
   not the new product target by default. New test evaluation follows a frozen
   validation-selected candidate; independent compatible assay remains needed
   before release-level superiority.

## Post correction

Current draft docs/posts/2026-11-29-minimol-own-models.ru.md focuses on actual
own model results and this failed prototype. docs/posts/README.md marks the
old mixture draft as archived. Its immutable evidence and figure are retained,
not relabeled as own-model achievements. No post publication/data or weight
upload/commit/deployment performed. Weights, arrays and caches remain ignored
local-use artifacts.
