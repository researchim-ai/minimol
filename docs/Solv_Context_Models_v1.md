# Solv-Context: bounded screen and negative holdout result

This stage adds a separate solvent/temperature task to the existing AqSolDB
water-solubility expert. Target is log10 reported solute mole fraction, not logM.
Data: BigSolDB2.2 record22648301, reviewed CC-BY-4.0; see
`LICENSES/BigSolDB22_Source_Review_v1.md`. Own tensors use the owner's Apache-2.0
choice, recorded separately in `configs/rights/model_weights_v2.json`.
No public upload occurred. This candidate is not selected for a quality release.

## Experiment and outcome

Prepared v2: TRAIN57086,validation9009,holdout6465 rows. Solute families are
disjoint; publications are not. Builder inspected all outcomes for preparation
QC. No earlier model fit/scoring read holdout labels before this stage's assessment.

The initial eight-fit screen compared concat and shared pair/inverse-temperature
architectures at widths128/256 and seeds11/29. The best neural recipe averaged
validation MAE0.71565, versus ExtraTrees0.70278. Its original confirmation gate
failed. All failed recipes are preserved.

A separately frozen follow-up tested one combined recipe: pair128, fragment
count dropout0.35, AdamWlr0.0003/wd0.01, one randomly sampled measured point per
solute/solvent/publication/form curve per epoch, batch1024. This does not create
new labels. Validation MAE: seed11=0.678685,29=0.665398,47=0.688642. All three
passed the micro-MAE gate. Family-macro validation MAE remained worse than the
control. These components were changed together; the experiment cannot establish
which component caused the validation improvement.

The assessment protocol was written before opening holdout model outcomes.
Fixed primary model was seed11, not whichever seed wins on test; fixed reference
was validation-selected ExtraTrees. Predictions were persisted before decoding
holdout labels. All6465rows/76solutes/56families were scored:

- Single215170parameters: MAE0.834480,RMSE1.012530,Spearman0.534336,family-macroMAE0.865567.
- Equal three-seed log-prediction mean645510parameters: MAE0.831426,RMSE1.001592,Spearman0.546525,family-macroMAE0.862963.
- ExtraTrees: MAE0.756940,RMSE0.946457,Spearman0.558780,family-macroMAE0.810804.
- Primary paired family-cluster bootstrap95% interval for single-minus-control
  MAE is[-0.006925,0.159345]; point difference+0.077540. Superiority is unsupported.

Holdout is now consumed. Do not select architecture, seed, calibration or blend
against it and describe the result as independent confirmation. This result is
specific to this task; it does not replace the earlier AqSolDB/GB1 results and
is not a Malinois comparison. Restricted inverse-T dependence is an inductive
bias, not an exact thermodynamic law or guaranteed monotonicity.

## Working inference and reproducibility

Bundle: `artifacts/solv_context_models_v1/assessment/bundle`; includes three
weights, TRAIN normalization, manifest/code hashes, Apache license and data
source notice. No raw tables, training rows, optimizer or control pickle in
this bundle. Inputs retain whole canonical SMILES including salts; no stripping
or neutralization. Exactly three input keys are accepted:

```json
[{"solute_smiles":"CCO","solvent_smiles":"O","temperature_K":298.15}]
```

```bash
minimol-solv-context artifacts/solv_context_models_v1/assessment/bundle queries.json
# Add --ensemble for the fixed three-seed mean of clipped log10 predictions.
```

Outputs: log10_mole_fraction and corresponding mole_fraction. Assumes stable
equilibrium phase; polymorph identity is not encoded. Only200..500K and at most
256atoms per whole SMILES are supported. Predictions have no calibrated
uncertainty/experimental validity guarantee. No fabricated XRD flags required
from an inference caller. Dataset curation requirements remain unchanged.

CPU replay on all9009validation rows matched GPU-saved seed11 predictions to
8.01e-7 maximum absolute error. A built wheel was installed into a separate
`--target` directory and successfully ran both single/ensemble inference from
`/tmp` without importing checkout source. Dependencies came from the existing
venv: this is not fresh dependency resolution or an OS compatibility matrix.
Receipt: `artifacts/solv_context_models_v1/installed_probe.json`.

## Next executable stage

Four agent tools were added: `solv.context.screen`, `solv.context.regularized`,
`solv.context.assess`, `solv.context.folds`. Existing tool count219 is an API
count, not a released-model count. Frozen configs reside in `configs/research/`.
Assessment artifacts are immutable; new output directories do not restore test
independence. Do not run assessment again to search for a better result.

TRAIN-only three-family-fold assignments have already been prepared through the
agent runner: `artifacts/solv_context_models_v1/folds_agent_run/folds`. No outcome
files, outer validation, or holdout were opened during fold preparation.
Inner validation row counts13531/30158/13397 are intentionally disclosed;
family grouping produces unequal sizes. Publication overlap1/3/4 means these
folds are not study-independent. No validation solute occurs as a training
solvent in these three folds.

Next: predeclare a small candidate list and fixed compute budget; fit within each
fold with fold-TRAIN-only normalization, compare matched ExtraTrees and report
per-fold micro, curve-macro and family-macro errors, both unweighted fold mean
and pooled out-of-fold errors. Require stability rather than a single favorable
validation split. This stage prepared folds but did not yet fit cross-validation
models. A new independent quality claim needs a genuinely new reviewed cohort,
not a renamed existing holdout. Wider phase coverage or fusion/solid-state
features need actual measured metadata and missingness-aware controls.

Canonical next queue: `configs/research/bio_next_stage_v26.json`. Existing five
release-kit profiles remain unchanged; this negative context candidate is separate.
