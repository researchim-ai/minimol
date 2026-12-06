# MixtureSol: measured binary mixtures and a compact research model

This stage adds a separate research task: predict reported log10solute mole
fraction from solute,two solvent components,declared solvent fractions and Kelvin
temperature. It does not silently merge mixture labels into AqSolDB or the
verified-stable-phase BigSol task.

## Source and independence review

MixtureSolDB v3,Zenodo record18660057:
https://zenodo.org/records/18660057 . Publisher explicitly declaresCCBY4.
See `LICENSES/MixtureSolDB_Source_Review_v1.md` for citation,transforms and scope.
Only mainCSV was acquired:41107737bytes,publisherMD5 and localSHA256 verified.
No authorweights/code,boiling-point table or abbreviation table were acquired.
Raw cache:`data/raw/mixturesol_v1`,ignored byGit. An exact matching cache is
reused;different config/content/code is refused rather than overwritten.

Metadata-first audit selected ONLY solute/solvent structures,fractions,basis,
temperature,publication and endpoint flag. No solubility columns were selected.
Conservative overlap compares all125752BigSolraw rows,not merely modelTRAIN.
Metadata report:`artifacts/mixture_source_v1/overlap/report.json`.

Of175166source rows,173716passed metadata QC:145115binary and28601pure endpoints.
1450were quarantined for structural/composition/temperature/publication issues.
158799rows overlapBigSolsolute identities,169247itschemicalfamilies,
119672itspublications. Only4381rows/38solutes are novel by BOTHfamily and
publication,including427pure endpoints. However,per-record verified stable
solid-phase/protocol information is unavailable. Thus this source DOES NOT yet
confirm the existing stable-phase single-solvent model. Binary mixtures are
outside that model's input contract. We did not score that model on these rows.

The publisher description enumeratesRecordID,but the downloadedCSV has19columns
and noRecordID. Our IDs are derived fromrawSHA256+source row,not invented author
IDs or target-dependent hashes. Original source rows remain traceable.

## Prepared measured task

`artifacts/mixture_data_v1/data`:145115binary measurements. Pure endpoints are
excluded. Explicit mass fractions are converted to mole fractions using component
average molar masses fromRDKit,not solvent-density guesses. Component SMILES are
sorted and fractions swapped consistently. All original fraction bases remain
traceable in raw/audit metadata. Whole salts retained;no neutralization/stripping.

Family-only roles were assigned before targetQC. Target uses reported solute
molefraction,notg/100g;positive finite≤1 and reportedlog consistency1e-4. All
145115binary metadata candidates passed targetQC. No labels averaged or generated.

- TRAIN79969rows/462solutes/325families.
- Validation20027rows/108solutes/80families.
- Holdout45119rows/233solutes/74families.

Solute/family roles do not overlap,but publications do:TRAIN/VAL11,TRAIN/holdout8,
VAL/holdout8. Not study-independent;fold sizes are unequal. BuilderQC decoded
binary targets across roles. Subsequent model fitting/scoring and export did not
open holdout inputs/labels. Labels and inputs are separate,pinned artifacts;
loader defaults toTRAIN/VAL and rejects outcome-derived input columns.

This task represents reported measured mixture solubility. Stable equilibrium
phase per record is NOT established and is not imputed as an experimental fact.

## First bounded model experiment

Controls on35symmetric descriptors:TRAIN-only unique-molecule descriptor scaling,
weighted solvent descriptor mean,composition-weighted squared contrast,
solute-interactions,composition and temperature terms. Swapping both components
and fractions leaves the feature vector unchanged. Fixed Ridgealpha10 and
ExtraTrees64/depth16/minleaf8/maxfeatures0.5/seed11;no controlHPO.

ValidationMAE:median0.846291,Ridge0.708128,ExtraTrees0.657202.
ExtraTrees family-macroMAE0.667800,RMSE0.825483,Spearman0.610049.

One predeclared own network:sharedMorgan-count+descriptor encoder128→64,symmetric
composition-weighted mean/contrast,solute interactions,temperature-aware head.
190785parameters per network,381570total for fixedseed11/29mean. Fraction
inputs are not confused with solute molefraction targets. Curve sampling selects
one measured condition per solute/solventpair/publication each epoch;all records
stay eligible. AdamWlr0.0003/wd0.01,L1,batch1024,fragmentdropout0.35,max160epochs,
90seconds per fit,min20epochs/patience30. No architecture search in this stage.

Seed11MAE0.662816,seed29MAE0.642002;fixedlog-meanensembleMAE0.635343,3.33%lower
thanExtraTrees. EnsembleSpearman0.637401,butRMSE0.831040 isworse andfamilymacro
0.671328 is slightlyworse. Gate required BOTHseeds beatcontrolMAE andensemble
familymacro no worse:FAILED. Do not select onlyseed29,claim an all-metric win,
or openholdout to search for a better story. This is a useful implemented
research candidate with incomplete stability evidence,not a selected qualityrelease.

Evidence:`artifacts/mixture_neural_v1/agent_run/screen/report.json`.

## Native usage and agent tools

Bundle:`artifacts/mixture_neural_v1/export_agent_run/export/bundle` contains two
ownweight files,TRAIN normalization,manifest,model card,Apache2license and
sourceCCBY4notice. No tables,optimizer,control pickle or replayfixtures.
Ownweight policy:`configs/rights/model_weights_v4.json`. No public upload.

```json
[{"solute_smiles":"CCN","solvent1_smiles":"CCO","solvent2_smiles":"O","fraction1":0.5,"fraction2":0.5,"fraction_type":"mass","temperature_K":298.15}]
```

```bash
minimol-mixture predict \
  artifacts/mixture_neural_v1/export_agent_run/export/bundle \
  --input artifacts/queries.json --out artifacts/mixture_predictions.json
```

Default uses the fixedtwo-seed arithmetic mean of clipped log10predictions.
`--single` requests fixedseed11. Outputslog10_mole_fraction andmole_fraction.
Onlyexplicitmass/molebases,binary fractions,200..500K andwholeSMILES≤256atoms.
Volume basis,pure endpoints,nonfinite/boolnumeric values and extra keys rejected.
No fabricated phase-control flag required from the user. Not a polymorph model,
uncertainty estimate or an experimental validity guarantee.

Nine typedtools added:mixture.source.fetch,mixture.source.verify,
mixture.overlap.audit,mixture.data.prepare,mixture.baseline.train,
mixture.neural.screen,mixture.bundle.export,mixture.bundle.verify,mixture.predict.
They return normal agent receipts where applicable. Fetch reuses verified cache.
GenericHubadapter remainsmetadata_only:dedicated tools preserve composition/task
semantics instead of pretending this is a one-SMILES regression table.

Actual training,export,cache reuse,source verification and prediction ran.
Native export replays32validation inputs against saved predictions without
reading labels. Installedwheelfrom/tmp replays32cases exactly,verifies solvent
swap invariance,rejects unsupported basis,and loadsminimol-mixture entrypoint.
Dependencies reused existingvenv,not a fresh resolver/OSmatrix.
Receipt:`artifacts/mixture_neural_v1/installed_probe.json`.

Hubdefaults:sourcesv23(52sources),modelseriesv38(121logicalentries/117verified
manifests/4planned),coveragev21(15domains,PASS0pinfailures),232typedoperations.
These are catalog/API counts,not public releases. Both the earlier negative
single-solvent candidate and the newer TRAIN-CV candidate are now discoverable.
Originalfiveprofile releasekit is unchanged. Other domains remain open.

## Next stage

Preserve all controls,two seeds,negativegate and unscoredholdout. Freeze a small
TRAIN-only groupedCV protocol with separate calibration families before further
architecture/objective selection;equalize sample budgets when comparing curve
versus measured-row sampling. Report family/system/row metrics and seed stability.
Only after an explicit development gate should a frozen mixture-specific
assessment decode the holdout once. Claims remain limited to measured mixture
scope and actual split independence. Single-solvent stable-phase confirmation
requires a genuinely matching reviewed cohort/phase evidence;427novelpure rows
are candidates for original-publication review,not a cleared benchmark.

Keep other directions moving via `configs/research/bio_next_stage_v28.json`.
RNAindependentvalidation,ADMETrights,CYP,protein/bindingtransfer,retro andLLM/VLM
are not marked complete by this molecular-property extension.
