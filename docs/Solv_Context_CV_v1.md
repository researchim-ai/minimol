# Solv-Context: TRAIN-only nested development and working refit

This stage follows the negative context result in `Solv_Context_Models_v1.md`.
It does not replace that consumed holdout result. The original validation9009
and holdout6465 were not opened by this stage's training or verification.

## Fixed experiment

Protocol: `configs/research/solv_context_cv_v1.json`. Three existing family folds
from original57086TRAINrows, two seeds11/29, three recipes, eighteen neural fits.
Within each fold, an additional structure-family hash split assigns20%of training
families to checkpoint calibration; evaluated families never select an epoch.
Normalization and target scaling use only the remaining core fit rows.
ExtraTrees uses those same core fit rows and representations,64trees,depth16,
minleaf8,maxfeatures0.25,seed11. No refit on calibration rows in this CV stage.

Recipes: shared pair network with inverse-temperature dependence and curve-balanced
sampling; identical network with uniform measured-row sampling; concat network
with curve-balanced sampling and flexible temperature inputs. All use fragment
count dropout0.35, AdamWlr0.0003/wd0.01,L1,batch1024,max160epochs,90sfitcap,
min20epochs/patience30. Each recipe samples the same number of examples per
epoch: number of core-TRAIN solute/solvent/publication/form curves. Uniform rows
are sampled without replacement per epoch, not an entire dense-table pass.
Every measured row remains eligible across epochs. Early stopping can produce
different total step counts; actual steps/timings are stored. No generated labels.

Primary is unweighted mean of three fold MAEs for the fixed seed11/29 average
of clipped log predictions. Gate requires≥2%meanfold improvement, no fold worse
than2%, strict pooledMAE improvement, pooled family/curve macroMAE no worse, and
all fits eligible. The candidate list/gate/code/data/folds were pinned before fits.

## Results

ExtraTrees meanfoldMAE0.687015,pooledMAE0.691327.

- Pair+curve:meanfoldMAE0.654954,4.67%point improvement;pooledMAE0.646203.
  FoldMAE0.680557/0.624944/0.659362 versuscontrol0.704408/0.701562/0.655076.
  Relative gains+3.39%/+10.92%/-0.65%. Gate passed.
- Pair+uniformrows:meanfoldMAE0.666202,3.03%gain,but worstfold4.18%worse
  and pooled familymacro worse. Gate failed.
- Concat+curve:meanfoldMAE0.679837,1.04%gain,but worstfold5.24%worse
  and pooled familymacro worse. Gate failed.

Selected pair+curve pooled curve-macroMAE0.658943 versus0.705140;
family-macroMAE0.719813 versus0.740783;RMSE0.839659 versus0.873139;
Spearman0.641788 versus0.606571. The primary comparison is the TWO-network
ensemble (430340parameters total), not a 215170parameter single-model claim.
Single seed11/29pooledMAE0.657400/0.672040 are secondary development results.

All18fits completed;total neural fit time10.71s,entire agent CV run88.66s,
including CPU ExtraTrees and scoring. Fixed controls dominate this short run's
runtime. No hours-long process remains running from this stage.

This supports curve-balanced sampling under this exact budget on these TRAIN
folds;it does not establish a universally best architecture. Three recipes were
selected using development predictions. Publications overlap across family folds,
fold sizes are unequal, and core fit sizes are reduced by calibration. No
independent/SOTA claim, confidence guarantee or claim of defeating Malinois.
The earlier negative holdout remains negative and consumed.

## Verification and full-TRAIN candidate

`solv.context.cv.verify` independently checks artifacts,record/family alignment,
recomputes metrics/gate and core-TRAIN normalization,then reloads all18tensor
checkpoints with weights_only=True on CPU. Maximum prediction difference1.324e-6.
No control pickle is deserialized by this verifier;no outer labels are accessed.
Evidence: `artifacts/solv_context_cv_v1/verify_agent_run/verification/report.json`.

Full originalTRAIN refit:both selected seeds;number of epochs is the median of
calibration-selected epochs across folds,49forseed11,22forseed29. No checkpoint
selection or scoring on old validation/holdout. Full fit57086rows/6392curves.
Native reload error1.334e-7. This is a working research candidate without new
independent assessment;CV metrics belong to fold models,not to this full refit.

Bundle: `artifacts/solv_context_cv_v1/refit_agent_run/refit/bundle`.
Contains two own-weight files,TRAIN normalization,manifest,model card,Apache2
license and BigSolDB2.2CCBY4 source/transform notice. No tables,TRAIN fixtures,
optimizer or control pickle. Weight policy:`configs/rights/model_weights_v3.json`.
No upload;original five release-kit profiles remain unchanged.

Input JSON is a nonempty list of records with exactly these fields:

```json
[{"solute_smiles":"CCO","solvent_smiles":"O","temperature_K":298.15}]
```

```bash
minimol-solv-context-cv predict \
  artifacts/solv_context_cv_v1/refit_agent_run/refit/bundle \
  --input artifacts/queries.json --out artifacts/context_predictions.json
```

Default is the fixed two-seed mean of clipped log10molefraction predictions;
`--single` requests fixedseed11. Whole salts retained;no neutralization/stripping.
200..500K,1..256atoms per wholeSMILES,stable equilibrium phase assumed,polymorph
not encoded. No fabricated experimental metadata required from the caller.

The actual built wheel was installed into a separate target and invoked from
/tmp;32replaycases matched exactly,invalid temperature rejected,CLI entrypoint
loaded. Wheel contains no weights/tables. Dependencies reused the existing venv;
this is not fresh dependency resolution or an OS support matrix. Agent prediction
also replayed32cases exactly. Installed probe:`artifacts/solv_context_cv_v1/installed_probe.json`.

Four additional typed tools:solv.context.cv,solv.context.cv.verify,
solv.context.cv.refit,solv.context.cv.predict. Total223APIoperations,not223models.

## What comes next

Preserve all fold/refit weights and initial negative results. Do not iterate
against the old holdout or choose a blend/seed using it. Do not broaden to more
architectures just to chase these folds. Freeze a prospective confirmation plan
with genuinely new reviewed measured data,aligned log-molefraction endpoint,
phase/context provenance and matched controls before decoding new outcomes.
Study-level transfer needs a source/publication separation audit;randomly
resplitting consumed records does not create independent evidence.

Continue the other model families in parallel according to
`configs/research/bio_next_stage_v27.json`;this development gain does not close
RNA,protein transfer,binding,retro,LLM/VLM or rights-review tasks.
