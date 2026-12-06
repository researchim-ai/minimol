# MixtureSol: nested development, exposure diagnostics and full-pass follow-up

This stage follows `MixtureSol_Workflow_v1.md`. It preserves the first single-VAL
point gain and its failed stability gate. Only originalTRAIN79969rows were
opened for fitting/scoring;originalVAL20027 andholdout45119 remained closed to
these new model runs. Dataset builder had previously read all roles for QC.
This study concerns reported binary-mixture solubility,not verified stable phase.

## Fixed nested protocol

Metadata-only three-fold preparation balances row counts greedily by whole
chemical family,largest first,stable hashed ties. Counts,not outcomes,determine
folds. Assignment is invariant to input row order. No family/solute overlap.
Shared publications are recorded;this is not study-independent validation.
Evidence:`artifacts/mixture_cv_v1/folds/report.json`.

Within each fold,additional calibration families choose an epoch. Core fit rows
alone determine target/descriptor normalization. Calibration and evaluated
families are disjoint. Evaluation labels never select a checkpoint;tests poison
evaluation labels and reproduce identical selected weights.

One architecture190785parameters/seed,three fixed samplers,two seeds11/29,
eighteen fits. Equal draws per epoch across the three samplers,namely number of
core-fit solute/solvent-pair/publication systems:

- curve_uniform:one random measured condition from each system.
- row_uniform:uniform measured rows,without replacement within each epoch.
- family_uniform:uniform chemical family,then system within family,then condition.

All:AdamWlr0.0003/wd0.01,L1,batch1024,fragmentdropout0.35,max160epochs,90sfitcap,
min20epochs/patience30. Early stopping can change total update counts. Matched
ExtraTrees35descriptors,64trees/depth16/minleaf8/maxfeatures0.5/seed11 uses exactly
the same core fit rows as the networks,not the calibration/evaluation rows.

Primary:unweighted mean foldMAE of fixedtwo-seed arithmetic mean of clipped log
predictions. Gate:≥2%meanfoldgain,no foldworse>2%,strictpooledrowMAEimprovement,
pooled family/systemmacro no worse,and each seed's meanfoldMAE better thancontrol;
all fits≥5completeepochs. Protocol pinned before fitting:
`configs/research/mixture_cv_v1.json`.

## Negative result

ExtraTrees meanfoldMAE0.755880. Neural fixedtwo-seed means:

- Curveuniform0.803087,6.25%worse.
- Rowuniform0.798581,5.65%worse.
- Familyuniform0.788037,4.25%worse.

All recipes failed the predeclared gate. No seed/recipe was promoted and no
holdout metrics were computed. These nested metrics use reduced core fit sets
and a different evaluation design from the earlier singleVAL result;the numbers
should not be interpreted as a change in a fixed test score.

Independent verification recomputes OOF metrics/gates,all core-TRAIN normalizers
and replays18checkpoints withweights_only=True onCPU,maxerror1.068e-6. No control
pickle is loaded by verification. Evidence:
`artifacts/mixture_cv_v1/verify_agent_run/verification/report.json`.

## Descriptive diagnostics

`mixture.cv.diagnose` reconstructs the exact NumPy sampler draws up to each
chosen epoch. Across the curve-uniform checkpoints only~20–78%of core fit rows
had appeared in updates. This is measured exposure,not a causal explanation.

The same task reports development errors by training-support covariates:
solvent-pair membership,composition/temperature ranges,publication overlap and
original fraction basis. Unseen pairs are kept separate from known-pair
extrapolation. No labels beyond originalTRAIN and no new fitting are required.

For curve-uniform:seen solvent-pair69032rows,MAE0.794736 vscontrol0.750657;
unseen pair10937rows,0.855798 vs0.788848. It also loses within measured composition
support (66491rows,0.792443 vs0.749943). These post-development slices do not
establish causality,independent subgroup findings or a winning new recipe.
Evidence:`artifacts/mixture_cv_v1/diagnose_agent_run/diagnostics/report.json`.

## One bounded coverage follow-up

Based on the exposure diagnostic,one new protocol was frozen BEFORE six new
fits:all rows exactly once per epoch,globally normalized inverse-system-size
weights in L1. The full-dataset weighted objective is algebraically the mean
of per-system mean absolute errors,matching curve-uniform sampling's objective.
A complete permutation is required before any checkpoint may be selected.
Architecture,optimizer,batch,family partitions,normalization,matchedcontrols and
robustness gate remain fixed. This is MOREupdates per epoch,not an equal-compute
comparison to the sampled runs. Actual steps/seconds are recorded.

`configs/research/mixture_fullpass_v1.json`;outputs:
`artifacts/mixture_fullpass_v1/agent_run/fullpass/report.json`.

Every selected checkpoint has100%core-fit row coverage. MeanfoldensembleMAE
0.833860 versuscontrol0.755880 (10.32%worse);foldMAE0.797588/0.867578/0.836414.
Gate failed. Six CPU checkpoints were independently reloaded and metrics/gate
recomputed;verification under`artifacts/mixture_fullpass_v1/verify_agent_run`.

Full exposure alone did not yield a winning recipe in this test. More steps,
gradient variance,importance weights and checkpoint selection differ from the
sampled run,so do not claim a causal isolation of coverage or a universal
architecture failure. No further search/thirdseed/holdout opening occurred here.

## Deliverables and next work

Six agent tools added:mixture.folds.prepare,mixture.cv,mixture.cv.verify,
mixture.cv.diagnose,mixture.fullpass,mixture.fullpass.verify. Total238operations,
not238models. Existing native inference packages/weights remain unchanged.
NewCV and fullpass tensors use owner's Apache2decision,exact hashes recorded
in`configs/rights/model_weights_v5.json`;not an inference or quality release.

Registryv39 andcoveragev22 now link negative nestedCV evidence to the mixture
research entries,without pretending fold models are the original deployed
weights. Counts remain121logical/117verified/4planned,15domains. Sourcecatalog
v23/52 unchanged. Originalfiveprofile researchkit unchanged. No upload/push.

Next small,predeclared hypothesis:descriptor-only compact MLP or descriptor
residual branch,using the same35features as the matchedcontrols,TRAIN-only
nestedfamilycalibration and fixed compute. Its point is to separate fingerprint
representation from the estimator/optimization issue;current evidence does not
establish that it will win. Do not expand fingerprintHPO against these consumed
folds or use holdout to select a seed/blend. Fresh test evaluation still requires
a passed development gate and a frozen one-time mixture-specific assessment.

Other domains remain open and keep their priorities:RNAindependent source,
ADMETrights/CYP,protein/bindingtransfer,retro andLLM/VLM. Queue:
`configs/research/bio_next_stage_v29.json`;agent entry:`AGENT_TASK.md`.
