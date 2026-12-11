# Задание агенту: Minimol

Основной исполняемый план: [docs/Research_Environment_Plan.md](docs/Research_Environment_Plan.md).

Цель после уточнения пользователя 1 декабря2026 — среда исследований молекул
и биологии для внешнего агента: данные, ML, LLM/VLM adaptation, эксперименты
и оценка. Actor/REINFORCE не требуются; acquisition-пилоты сохранены как история,
не продолжать их автоматически. Серия собственных моделей — часть платформы.
Контракты данных, первые training/evaluation backends и возобновляемые typed sessions
реализованы; актуальные результаты и ближайшая очередь указаны ниже. Исторический Decision/Reg
план docs/AGENT_EXECUTION_PLAN.md больше не определяет основную очередь.

Не считать synthetic benchmark подтверждением biological quality; не выбирать
модель по test; не перезаписывать старые runs и текущую работу. Записывать
результаты и task status в `artifacts/execution/`. Публикация данных/весов
не входит в автоматическое выполнение. При NO-GO сохранять отрицательные
результаты и продолжать независимые задачи, не обещать superiority.

Контекст реализации: [Decision_LoRA_and_Benchmark](docs/Decision_LoRA_and_Benchmark.md)
и [Decision_Model_Next_Stage](docs/Decision_Model_Next_Stage.md).

Этот файл — точка входа в задание, не новые постоянные правила для репозитория.

## Перед продолжением

<!-- LOCAL_AGENT_CLEAN_BENCHMARK_V1 -->
CURRENT: docs/Agent_Local_Clean_Run_v1.md; program minimol_own_series_v18.json.
Local current-chat agent14/14 public tasks,49.41s participantwall after preparation.
No external/subagent comparison; fullcheckout/gradercode available, NOT isolated
or blinded. Explicit local_agent kind, independent_agent_evaluated=False, costnull.
Clean35wheelCPUenv restored offline. Operator newreference fit BEFORE start;
2participant train/reproduce runs +6nativeRNA inference commands,8executionreceipts.
535CYPdevelopment rows387TRAIN/148VAL, exact3control arrays/splits/predictions/
parenthash verified. No relaxed grading; matched dependency/source publicbinding.
Evidence/units/contracts answers from public files; negativewrongunits13/14.
Publicexport34files689118bytes contains no evaluator/operatorreference/submissions.
38testsPASS. Artifacts/agent_local_clean_v1 score,logs,disclosure,executionreport.
Old wheel/models unchanged; benchmarkaddition runs from current source operator.
No newbiology fits/rawTESTqueries/publicupload; both stabilityTESTs consumed.
Next: independently supervised agentrun with actual restrictedmounts and usage,
plus final per-family release readiness. Local14/14 is useful workflow evidence,
not modelquality/SOTA or proof against contamination. Earlier next/status historic.

<!-- OWN_CLEAN_DEPENDENCY_INSTALL_V1 -->
CURRENT: docs/Own_Clean_Installation_v1.md; program minimol_own_series_v17.json.
35dependencies installed in isolated Python3.12/LinuxCPU venv, all distributions
inside venv; systemsite=False, Torch2.7.0+cpu. Firstcleanrun failed: PyArrow26.0.1
requires NumPy2 despite successful pipcheck. Pin23.0.0 in new releasev2 fixes
NumPy1.26.4 compatibility; firstfailure preserved, corrected online25profilesPASS.
Then SECONDNEWcleanvenv installed35wheels via --no-index --require-hashes with
network audit blocked, pipcheck +25profilesPASS, 23goldenoutputs EXACT.
All dependency versions equal across both envs; no inherited working dependencies.
Wheelhouse351645502bytes ignored; exact SHA lock. Includes setuptools vendored
metadata handling. Current bundle artifacts/own_install_release_v2/release,
script scripts/replay_clean_offline_v1.py accepts release+lock+wheelhouse+newout.
Evidence artifacts/own_clean_install_v1/{online_verified,offline_verified,lock};
execution_report.json.36relevanttestsPASS. No fits/targets/scientific changes.
Local-only; no defaultpromotion. BBB gain unconfirmed. Both stabilityTESTs consumed.
Next: independent external-agent benchmark and final per-family release readiness.
Older clean-install-pending sections below are historical creation snapshots.

<!-- OWN_UNIFIED_INSTALL_RELEASE_V1 -->
CURRENT: docs/Own_Release_Acceptance_v1.md; program minimol_own_series_v16.json.
Local7asset set artifacts/own_install_release_v1/release, stdlib installer,
current verified wheel + unchanged ownseriesv2/MegaScale archives/notices.
25profiles installed+replayed successfully in new venv outside checkout:
23series goldenexamples+2MegaScale smoke. BBB gain still unconfirmed.
Explicit --system-site-packages reuses caller-venv/base dependencies; NOT clean
installation. Default clean mode exists but unverified; direct constraints,
not full transitive/hash lock. RDKit inheritance + bytecode preflight issues
fixed, failedattempt receipts preserved. Runtime origins from installedwheel.
31relevanttestsPASS. No fits/targetqueries/qualitychanges/public/defaultpromotion.
Next: clean dependency install+resolved lock, independent external-agent benchmark.
Both stabilityTESTs consumed. Scientific improvement needs new cohort.
Older CURRENT/installation-pending sections below are historical snapshots.

<!-- MEGASCALE_INSTALLED_LAB_RUNTIME_V1 -->
CURRENT integration: docs/MegaScale_Installed_Runtime_v1.md;
program configs/research/minimol_own_series_v15.json. Scientific results unchanged.
New minimol-megascale and minimol-lab megascale inspect/verify/examples/predict;
explicit candidate42077 or Ridge602 profiles. Old stability96k CLI unchanged.
Installed wheel + relocated unchanged evaluated archive replayed all22281inputs:
candidate error0, Ridge8.88e-16. Python-I/source/config/data/oldartifact reads,
network/research imports blocked. Ridge first replay with Torch import blocked.
No targets read, no fits or reassessment. Existing system dependencies reused;
NOT a clean dependency installation. Local-only; no default-series promotion.
Evidence artifacts/megascale_installed_v1/verification.json and execution_report.json.
Next: unified install + clean dependencies, external-agent benchmark, release-family
readiness; new scientific improvement needs new cohort. Both TESTs CONSUMED.
Older CURRENT/SEALED/installation-pending sections below are historical snapshots.

<!-- MEGASCALE_NEW_TEST42K_EVALUATED_V1 -->
CURRENT: docs/MegaScale_Holdout_v1.md; program minimol_own_series_v14.json.
IMPORTANT: BOTH stability holdouts are NOW CONSUMED: old12ProteinGym contexts
and new14MegaScale references/8components. Older SEALED/unassessed entries are
historical creation snapshots. No newHPO/routing/strength selection on either TEST.
Frozen42kresidual0.5 candidate +Ridge/ET/additive3mean predictions persisted
BEFORE explicit newTEST ddG_ML query. Same firstraw occurrence dedup. All22281
finite targets,14refs/8components preserved. Oneattempt marker forbids repeats.
Observed strictgate PASS. Component MAE/rho:candidate0.646296/0.616950,
Ridge0.653952/0.622689,ET0.726963/0.553566,prior95kNN0.680058/0.588282.
CandidateMAE−1.17%vsRidge,6/8components+10/14refs better, but rankslightlyLOWER.
MAEdeltaCIvsRidge[-0.020441,+0.002436] includeszero; no statistically established
Ridge superiority/formalnoninferiority/SOTA/independentlab claim. AllsameTsuboyama
study. vs95kNNMAE−4.96%,2.26xfewerparams on SAME newcohort (not old96kTEST).
Independent4method/hierarchy/QC/bootstrap/control+84native record replayPASS;
maxerror4.77e-7. No newtraining or recipechanges. Numeric rereplay usescachedtargets.
Local evaluated package artifacts/megascale_evaluated_v1/package,186209bytearchive.
Same preTESTweights, addedqualityreceipt/currentAPI; innercandidate creationstatus
unchanged. python -m minimol.megascale_evaluated predict --profile candidate|ridge.
Defaultcandidate42077params, pre-registeredbaselineRidge602profile available as
explicit alternative; no test-based switching of primary model. Ridgeprofile
runs withTorch import blocked. Bothprofiles archive84recordreplay EXACT.
Installedwheel/cleandependency check for42k notdone; old96kproofdoesnottransfer.
No publicupload/defaultseries promotion. Scope37–72AA,1–2substitutions,noWT,
rawddGregression,not established experimental calibration/clinical uncertainty.
Next: integrate/check installation ofthisevaluated42kpackage, preservequality
tradeoffs; newscientific selection needs newcontexts/newfrozenholdout,preferably
anotherstudy. Do not equate packaging with a new biological improvement.

<!-- MEGASCALE_TRAIN_CV_RESIDUAL_CANDIDATE_V1 -->
CURRENT: docs/MegaScale_Train_CV_v1.md; program minimol_own_series_v13.json.
Preregistered5component-fold CV ONLY inside219TRAINrefs/43components/223085rows.
Grid:Ridgealpha1/10/100; alpha10+zerohead residual13825params/seeds11/29/47,
strength0.1/0.25/0.5.2000updates/batch4096,lr0.0003,dropout0.2,wd0.01.
Same hierarchyweights; foldTRAIN Ridge residualstd only; no checkpoint/seedsearch.
15CVRidgefits+15CVneuralfits; selectedresidual0.5 improvedMAE5/5folds.
OOFcomponentMAE/rho:Ridge10 0.727813/0.544482,selected0.720070/0.553088.
OOF usedforselection, not unbiased confirmation. FoldTRAIN sets overlap.
Selection persisted then3NEWfullTRAIN residualfits +cachedfullTRAINRidge10,
weights/model_lock BEFORE loadingvalidation.18neuralfits+15Ridgecompleted total.
ONEchosenmethod VALcomponentMAE/rho0.650541/0.599231 vsRidge0.654247/0.589654,
ET0.740945/0.469317. ObservedadvancementgatePASS, MAE−0.57%,5/8componentsbetter.
DescriptiveMAEdeltaCI[-0.018114,+0.008762] includeszero. PriorVALwasalreadyseen;
not a fresh/blind/independentconfirmation, NOT a newTESTvictory.
Candidate42077parameters=602sharedRidge+3x13825residual. Data-free research package
artifacts/megascale_cv_v1/package; python -m minimol.megascale_candidate predict.
Scope37–72AA,1–2substitutions,WTunsupported;rawddGscore,notcalibrateduncertainty.
Independent6methodOOF/hierarchy/30foldmodel replay+64finalrecords PASS,
maxerror2.09e-7. Native96VALrecords replay4.48e-8. Installedwheelcheck forTHIS
candidate notdone; old96kportableproof doesnot transfer. No public/defaultpromotion.
OLD12proteinTEST remainsCONSUMED; NEW14proteinTEST remainsSEALED. No rawqueries.
Next: freeze selected42kcandidate+controls/metrics BEFORE oneNEWTESTassessment;
no gridextension or routingchanges onseenVAL. Keep negative outcomes/history.

<!-- MEGASCALE_TRAINED_DEVELOPMENT_V1 -->
CURRENT fit: docs/MegaScale_Training_v1.md; program minimol_own_series_v12.json.
Fresh219TRAINrefs/43components/223085variants,10VALrefs/8components/14651variants.
3de novo31745parameter additive fits,2000updates/batch4096;Ridge+ET64controls.
Hierarchical equalcomponent/equalref/equalrowweights; TRAINweighted targetstd only.
Predefined componentMAE vsBOTHcontrols/rho-.01/referenceMAEguard gate FAILED.
Componentmacro MAE/rho: Ridge0.654247/0.589654,ET0.740945/0.469317,
neuralmean0.705732/0.558588,router0.707061/0.549918. No selectedcandidate/release.
Reference macroMAE:Ridge0.679449,mean0.727334,router0.728397. Router0/10refMAEwins.
Singles neuralworseRidge; doubles neuralbetter but only3refs/3components. Do not
posthoc reverse router and call it a new validated win. Differentcohort/lossweights
than previous study, no causal conclusion about moredata or architecture alone.
Initial concurrency runner stalled, no completedcheckpoint/control; exactownPID
terminated224s, logs/abortreceipt retained. Suspectedthreadpoolconflict, stackread
notpermitted, causeunproven. Sequentialv2 same recipe completed:RAMprep12.83s,
suite146.33s (controls140.24s, neural3fits≈6s). No statisticaloutcome-based amendment.
Independent8method/hierarchy/control/3checkpoint replayPASS;39neural records
within4.77e-7 CPU/GPU.95relevanttests pass. No newrawqueries/TESTtargetreads.
OLD12proteinTEST remainsCONSUMED; NEW14proteinTEST remainsSEALED. Old portable96k
weights/quality unchanged, no defaultpromotion/publicupload. Currentartifacts
artifacts/megascale_training_v2/run +verification/execution reports.
Next: component-group folds insideTRAIN219 refs to validate regularization/residual
strength/single-double stability; preserve fixedcontrols cache when data/weights
unchanged. No more unlabelled VAL routing/architecture sweep, no premature TEST.

<!-- MEGASCALE_FRESH_DATA_EXPANSION_V1 -->
CURRENT data: docs/MegaScale_Expansion_v1.md; program minimol_own_series_v11.json.
Curated RosettaCommons/MegaScale dataset3 pinnedrevision f27fb1f61a7e835a1c05aa7fd3c2ea9fbbdf8508,
CC-BY4 terms/paths/SHA in configs/data/megascale_expansion_v1.json and source notice.
One233585731byte Parquet acquired; no authorcode/structures/weights. SameTsuboyama
study, not independentlab/private contaminationfree benchmark.
Input-only607839rows/412WT_name/130WT_cluster inspected;404scope-consistent refs.
Strict37–72AA,1–2canonical nonsynonymous substitutions,min50inputvariants/ref;
first rawrow dedup per(ref,variant),4071duplicate rows removed BEFORE targets.
Graph unions publisherWT_cluster +globaledit similarity>=0.5. Entire components
connected toANY prior64reference quarantined:161refs/261337variants excluded.
Fresh243refs/59components:TRAIN219refs/43components/223085variants,
VAL10refs/8components/14651variants, NEWTEST14refs/8components/22281INPUTS ONLY.
Allroles persisted before explicit TRAIN/VAL ddG_ML projection;237736finite targets.
NO NEWTESTtarget query/file/assessment, no newmodel fits. Old12proteinTEST remains
CONSUMED. New14proteinTEST is a DIFFERENT cohort, now SEALED. Do not mix statuses.
Independent521354input reconstructions,237736targetreplays,reference/cluster/exact
variant overlap checks pass. TRAIN-only annotation sanity:Stabilizing_mut is NOT
simply ddG>0; keep continuous endpoint, do not invent binary labels.
Prepared artifacts/megascale_expansion_v1/prepared/{train,validation}.parquet;
references/roles in split_lock.json,test_inputs.parquet hasNOtargets.
Source/prepare/verify scripts provided. Existing portable96kweights/quality untouched.
Next: preregister freshTRAIN-only Ridge+compact model fits, explicit reference/
cluster macro metrics and targetscale; choose onnewVAL, freeze BEFORE newTEST.
No oldTESTHPO. No publicupload, raw/preparedtables ignored byGit.

<!-- STABILITY_PORTABLE_LAB_RUNTIME_V1 -->
CURRENT integration: docs/Stability_Portable_Runtime_v1.md;
program configs/research/minimol_own_series_v10.json. Same scientific96kmodel,
no newfits/HPO/rawlabels/TESTassessment.12TEST proteins remain CONSUMED.
Historical evaluated package pinned checkout paths; preserved unmodified.
New portable package copies all4trainedpayloads byte-for-byte, pins modules by
installed module.__file__, includes unchanged quality/verification and notices.
Native minimol-stability and minimol-lab stability: inspect/verify/examples/predict/rank.
Rank requires one reference, stableties/inputindex; predict preservesIDs, rejects
out-of-scope37–72AA/max2substitution inputs and alteredpayloads. No defaultseriespromotion.
Wheel installed into separate target; archive relocated to/tmp; isolatedPython-I
with source/config/data/oldartifact opens/network/research-Carbon imports blocked.
All23067frozen router predictions replay EXACTLY(maxerror0); no target reads.
Dedicated runtime imports onlyNumPy/Torch plus purefeature helpers; no pandas,
sklearn,pyarrow,Transformers,RDKit loaded. LabCLI uses normalbase dependencies.
Existing systemdependencies reused, NOT fresh-machine dependency install.
New local artifacts: artifacts/stability_portable_v1/{package,dist,installed};
archive and SHA/size in package_receipt.json. Nothing uploaded/committed.
Next: broadermeasured protein contexts plus reference-overlap audit/newholdout;
separate clean-dependency install when feasible. No HPO on consumed12proteinTEST.

<!-- STABILITY_TRAIN_CV_AND_RESERVED_TEST_V1 -->
CURRENT: docs/Protein_Stability_Holdout_v1.md; program minimol_own_series_v9.json.
IMPORTANT: the12stability TEST proteins are NOW CONSUMED. Older sealed/unassessed
entries below describe historical snapshots; no further TEST-based HPO/selection.
TRAIN-only5foldCV on40proteins/69969rows:15new31745parameter neuralfits+5Ridgefits.
Each fold refits branches without heldout proteins; no fullTRAIN checkpoint reused.
Router OOF MAE0.694345/rho0.547502 vsRidge0.711217/0.551878; MAE wins5/5folds,
passes preregistered MAE/rho tolerance0.01/majority gate. Development, not external confirmation.
Then froze configs/research/stability_holdout_v1.json and all5method predictions
BEFORE explicit numeric TEST query. No new fits or recipe changes before TEST.
12reservedproteins/23067rows: router95837params MAE0.820593/rho0.614232;
Ridge0.831518/0.599581; ET0.807399/0.575705; prior3MLPmean0.913235/0.570381;
priorfixedseed11MLP0.922168/0.562228. Observed gate passes; MAE gain1.31%vsRidge,
8/12proteinsbetter. Paired bootstrap MAE deltaCI[-0.02643,+0.00299] includeszero;
no statistically established Ridge superiority or all-baseline/SOTA claim.
Oldneuralmean MAE improves10.14%, parametercount shrinks2.67x. Same-study,
shortdomain37–72AA max2mutations; not family/lab/clinical or calibratedkcal/mol claim.
Independent5method/12protein metrics and128native TEST records replay exactly.
Original TEST manifest caught finalstdout before completion; onlythatlog changed,
source/evaluation untouched. Append-only finalization verified exact JSON log,
originalmanifest retained, finalmanifest audited. No labelreread or refit.
Local evaluated package artifacts/stability_evaluated_v1/package and377006byte
archive; no publicupload/defaultseries promotion. Native python -m
minimol.stability_evaluated predict returns currenttestconsumed quality receipt;
inner historicalmodel creationstatus remains unchanged. Existing-dependency
archive extraction/native replay exact; clean-dependency install unverified.
Next: agent-facing integration/installation checks, broadermeasured proteins with
reference overlap audit and genuinely new frozenholdout. Retain all scientific
negative results. No more tuning on this12protein TEST.

<!-- STABILITY_CANDIDATES_AND_EXPLORATORY_ROUTER_V1 -->
Latest development: docs/Protein_Stability_Candidates_v1.md; current program
configs/research/minimol_own_series_v8.json.6newfits(2arms×3seeds),1000updates,
2048batch, same40TRAIN/12VAL proteins.12TEST proteins remain sealed.
Frozen Ridge-residual85k and additive-site31.7k means both failed MAE/rho gate:
residual0.740928/0.574086;additive0.780872/0.528058;Ridge0.717410/0.571704.
Preserve original NO-GO. TRAIN diagnostic2560rows suggests fit/generalization gap,
not proof of one causal defect. No further unlabelled architecture sweep.
POST-OUTCOME discovery: additive singlesMAE0.687103 vsRidge0.724783; doubles worse.
Separate preregistered exploratory router (no newfits/mixingcoefficients):
one substitution→additive3mean;two→Ridge;WT→0. SameVAL aggregate0.688504MAE,
0.585582rho; MAE−4.03% vsRidge,8/12proteinsbetter. Posthoc/exploratory, notTESTwin.
Bundle artifacts/stability_router_v1/bundle408258bytes,95837totalparameters
(3×31745 +602sharedRidge); not one31knetwork. researchonly/no defaultpromotion.
Native python -m minimol.stability_router predict preservesIDs/routing, scope37–72AA,
max2substitutions.96recordCPUreplay within1.20e-7;37tests/Ruff pass.
Original data/weights/source pins untouched. No raw shard/TESTtarget reads or downloads.
Next: protein-group TRAIN-internal development to check router specialization,
freeze finalrecipe/comparisons BEFORE oneTESTassessment; broadermeasured proteins
with reference-overlap checks. Do not frame consumedVAL as confirmation.

<!-- PROTEIN_STABILITY_PILOT_V1 -->
Latest NEW own-model task: docs/Protein_Stability_Pilot_v1.md, scientific protocol
configs/research/protein_stability_v1.json, current program minimol_own_series_v7.json.
64Tsuboyama measured stability assays reuse pinned cached DMS shards; no newdownload.
CC-BY4 original Zenodo data + MIT processed ProteinGym notice recorded separately.
Not GFP fluorescence: do not mix LOV/phototropin and GFP brightness implicitly.
Grouped references split40TRAIN/12VAL/12TEST;69969/24775/23067variants. SameUniProt
or edit-similarity>=0.5 components; not a family-heldout or independentlab claim.
All publisher counts/reconstructions exact; no exact variant sequence crosses roles.
TEST targets not requested/persisted; Arrow mixed-shard byte isolation not guaranteed.
3de novo85377parameter MLPs,1000updates,2048batch,601physical features, assay-balanced
MSE; no GFP weights/labels reused. Three-seed mean256131parameters: VAL macro
Spearman0.578684/MAE0.752598; ET0.486838/0.733613; Ridge0.571704/0.717410.
Fixedseed11 rho0.584055, others0.571987/0.553537. Mean beats ET11/12proteins but
Ridge6/12, no broad superiority or default promotion.12TEST proteins remain sealed.
7methods independently replay;48nativeCPU records matchGPU within2.39e-7;
23relevant tests pass. Local inference python -m minimol.protein_stability_inference.
Original runner completed fits/report then exclusive status.json write failed;
source/protocol/logs preserved. Separate finalizer appended completion/manifest,
NO refit; corrected train_protein_stability_v2 +execution amendment ready, unexecuted.
Treat run/completion.json as terminal; initial status.json is historical RUNNING.
Next: development-only offset/error/single-double diagnosis, one matched bounded
Ridge-residual/context candidate, then freeze BEFORE one TEST assessment.

<!-- FLUORO_TRAIN_ONLY_PROTEIN_CV_V1 -->
Latest development: docs/Fluoro_Protein_Validation_v1.md, protocols
fluoro_protein_cv_v1/v2.json, current program minimol_own_series_v6.json.
Only prior50,400TRAIN rows used: two full-protein development folds,3seeds,
600updates each;24new85,377parameter fits across4projection arms. NO oldinnerVAL,
Q8WTC7 or Sarkisyan arrays read. All fits from scratch, no old checkpoint init.
Mean Spearman: oldfloat32zscore-0.119922; stablefloat64stats0.226126;
physical0.289395; no_reference0.288269. ET0.423348/count0.378695/Ridge0.278004.
Physical selected among neural arms but no control superiority/release promotion.
TRAIN numerical audit found20–21exact constant features/fold with falsefloat32
std above1e-6 (up to0.000437). New versioned float64-statistics helper fixes it;
legacy code/weights untouched. The extra6fits were preregistered after that
TRAIN-only numerical finding. Not a blind four-arm test or independent study.
24cached metric/checkpoint replays pass. New-projection CPU/CUDA error<=3.58e-7;
legacy zscore abs1.22e-4 on scores up to328 needs documented relative tolerance.
Initial absolute-check failure retained.16relevant tests/Ruff passed. Total
measured runtime≈24.7s+4.7s, not an external throughput guarantee. No external
reassessment/new data/upload. Next: more measured training proteins and genuinely
new holdout, protein-level development and within-count ranking; no consumed-test HPO.

<!-- FLUORO_EXTERNAL_FROZEN_ASSESSMENT_V1 -->
Latest science: docs/Fluoro_External_Assessment_v1.md, executed protocol
configs/research/fluoro_external_v2.json, current program minimol_own_series_v5.json.
Frozen85,377parameter model/controls evaluated on GFP_AEQVI_Sarkisyan_2016.
Initial input-only v1 freeze rejected1exact full-sequence match to oldcoldQ8WTC7;
0TRAIN/innerVAL matches. Before labels, v2 excluded ALL exact prior-role sequences:
51,713scored from51,714publisher mutants. Initial protocol/runner/audit retained.
All-method predictions pinned before external numeric targets. NO new fits or
model selection. Spearman: neural0.404537,ET0.563294,Ridge0.491788,count0.546487.
Within-count macro:neural0.096623,ET0.098148,Ridge0.123178,countundefined. Do not
promote universal fluorescence: no external transfer advantage. Samefamily/shared
authors, differentpublication, not independentlab/private contaminationfree test.
Both Q8WTC7 and Sarkisyan2016 now consumed: no further tuning framed as fresh test.
Input-only shift audit: reference-composition60%values outsideTRAINrange, allrows;
rare substitution standardized|z|up to224.5. Descriptive, not causal proof. No
clipping/adaptation performed.10relevant tests and independent metric replay pass.
CLI minimol-lab fluoro-external freeze/predict/assess; immutable locks refuse
protocol/runtime/payload changes and repeat assessment. Cached DMS sources reused,
no clinical/teacher/author code downloads, no public upload. Prior archives intact.
Next: new measured proteins/study and fresh frozen holdout, protein-level development
folds plus count-stratified ranking; retain default RNA/CYP/Solv/GB1 series.

<!-- FLUORO85K_SCIENTIFIC_PILOT_V1 -->
Latest NEW own-model training: docs/Fluoro_Transfer_Pilot_v1.md,
configs/research/fluoro_transfer_v1.json; current program minimol_own_series_v4.json.
85,377parameter shared GFP rank MLP trained from scratch,600steps,seed11,
50,400TRAIN/5,516innerVAL from2Somermeyer GFPs; thirdwhole protein33,510cold rows.
All89,426mutant/reference reconstructions exact; position-set hash splits and
exact fullsequence roles disjoint. No protein-ID head, MSA, pretrained/teacher.
InnerVAL macroSpearman0.866511 vsET0.717773, Ridge0.685114, count0.375020.
Cold neural0.336866 vsET0.340287, Ridge0.290161,count0.247830: no transfer superiority.
Third protein now consumed, not a future fresh test. Same-study homologs, not
heldout-family/lab evidence. Do not select follow-up hyperparameters on cold.
Native API minimol-lab fluoro inspect/predict exposes explicit3reference contexts;
uncalibrated rank score, not absolute fluorescence/probability. Kept separate
from default own-series v2 as research prototype. Native CPU/CUDA replay error
2.38e-7; independent cached metrics and exact numerical control exports verified.
Controls refit only for deterministic technical verification, not new selection.
Source URLs/hash/size/conditions: configs/data/fluoro_transfer_v1.json and
LICENSES/Fluoro_Transfer_v1.md. Reproducible fetch scripts/fetch_fluoro_v2.py;
failed range probes archived locally, bounded five DMS shards acquired (~111MB),
no clinical shards or author GPL code/weights. Original repository/article/data
conditions recorded separately, raw data stay ignored. Arrow row filtering is
not a byte-level mixed-shard label-isolation guarantee; cold not used in fit.
Next: new measured assays/study and genuinely new frozen holdout, source QA,
then a justified transfer-representation study. No automatic CDS/Carbon chase.

<!-- OWN_SERIES_EXTENDED_V2 -->
Latest own-series infrastructure: docs/Own_Series_Extended_v2.md,
configs/research/minimol_own_series_v3.json, configs/models/own_series_v2.json.
minimol-lab series now defaults to extended v2; explicit v1 root preserves v1.
Six task families/12task contracts/23inference profiles; not23architectures.
Core RNA/CYP package remains nested intact. Added existing Solv381,634single/
1,144,902ensemble, optional unconfirmed BBB/logBB1,175,491, GB1fitness19,073/
57,219. No new fits or quality assessment. BBB primary gain unconfirmed, excluded
from default molecule panel; explicit --include-bbb-screen, preserve nulls.
New panel predicts Solv+6CYP with per-endpoint native values/units/invalid flags;
--ensemble optional, no automatic drug-suitability ranking. GB1 rank-variants
sorts exact Wu2016 four-site predictions with stable ties and WT/uncertainty flags.
All23profiles passed source and installed-wheel CPU replay at0error;35relevant
tests passed. Real single/ensemble+BBB panels and GB1 ranking executed. Source/
config/rawdata reads blocked in installed acceptance, not clean deps installation.
Archive/wheel local only; old v1 archive and original release preserved. No Carbon
required. Next scientific work: preregistered multi-assay protein fitness with
protein/family split and recorded source terms, not automatic CDS training or
consumed-test HPO. Do not equate packaging/replay with new biological quality.

<!-- OWN_SERIES_RUNTIME_V1 -->
Latest own-series implementation: docs/Own_Series_Runtime_v1.md,
configs/research/minimol_own_series_v2.json, configs/models/own_series_v1.json.
minimol-lab series list/inspect/verify/predict/examples uses native frozen runtimes.
Local package artifacts/own_series_v1/package:3families,9task/context endpoints,
18single/ensemble profiles reusing24stored seed networks (3,866,091total stored
parameters). MRL20,633single; stability24,762shared single; sixCYP207,217single.
Not18architectures; human/mouse stability share weights. No Carbon required.
Archive and wheel prepared locally, no upload.46relevant tests; all18profiles
passed source and installed-wheel CPU replay with0max error. Installed origins
verified, checkout source/config/rawdata and Carbon/Transformers/research imports
blocked in that check. Dependencies from existing venv, not clean-machine proof.
No new training or test assessment. Notice/source cards and invalid-SMILES fixed
TRAIN-prior fallback retained. Do not equate example replay with biological quality.
Next: clean dependency bootstrap, then optional molecular-properties/GB1 package
or preregistered new protein/regulatory study. Earlier CDS queue stays nondefault.
Changing runtime source invalidates old research_sessions by design; create new
sessions rather than silently bypassing runtime identity checks.

<!-- OWN_SERIES_OUTSIDE_CARBON_A_V1 -->
LATEST USER STEERING: prioritize OWN compact models on tasks outside Carbon-A
native DNA/CDS annotation. See docs/Own_Model_Series_v1.md and
configs/research/minimol_own_series_v1.json. This overrides earlier automatic
next-step instructions to train CDS/phase heads or chase Carbon-A superiority.
Do not delete historical checkpoints or disable the optional Carbon lab tool.
First own-series release candidates: observed-context RNA translation, shared
human/mouse stability PC1, and six molecular CYP endpoints; these already have
trained local bundles. Next: inventory/own-series index, native task examples,
package/bootstrap/clean-install checks. Do not equate packaging with new training
or claim local bundles publicly downloadable. Further families: supported
molecular properties, assay-specific protein fitness, measured regulatory
activity, then validated retrosynthesis ranking. Regulatory DNA activity has a
different endpoint from CDS even though both consume DNA. Preserve consumed
TEST restrictions and task-specific source notices. No new CDS training by default.

<!-- LAB_ALPHA_THREE_STUDIES_V1_08DEC -->
Latest infrastructure: docs/Lab_Alpha_v1.md, configs/lab/alpha_v1.json.
minimol-lab alpha list/doctor/create/run/resume/verify/status/cancel composes
existing research_sessions, not a second scheduler. Nine new typed operations,
304total. Three real studies completed13jobs: molecules fresh fit/reproduce/
exact portable array verification; RNA seed11 fresh30epoch/390update fit with
exact tensor/VAL replay plus native API replay; DNA original yeast2040bp crop,
GFF CDS-union/native Carbon reference benchmark/payload verification onGPU0.
READY_INPUTS means existing checked assets, not executed or biologically validated.
RNA inference uses existing bundle after equality proof; no three-seed rebuild.
DNA route does not train own model, yeast is publisher eval/seen; its tiny F1=1
is not broad quality. Resume verified no extra attempts.55relevant tests passed.
Relocated source-checkout molecule run passed using existing venv dependencies;
not a fresh-machine/wheel-only installation. Weights/data remain local, no upload.
Source/asset/runtime identity locks reject changes on resume. New-code changes
require new sessions. External-agent protocol prepared, NOT executed. Keep
independent_agent_evaluated=false; no provider costs without usage receipts.
Next release blockers: portable asset bootstrap and clean environment installation,
then supervised independent agent study. Own DNA scientific next step remains
verified TRAIN-GFF/phase/boundary labels before bounded structured-head experiment.

<!-- CARBON_A_LAB_V1_08DEC -->
Carbon-A is now a local lab instrument, not just historical benchmark scripts:
minimol-lab carbon / minimol-carbon / python -m minimol.carbon_lab.
See docs/Carbon_A_Lab_v1.md and configs/lab/carbon_a_tasks_v1.json.
Seven implemented scenarios: cds_tracks/reference_benchmark/rc_consistency/
context_sensitivity/substitution_scan/pseudo_labels/hard_examples. Separate
prepare-reference GFF→binary-CDS exporter and verify run integrity command.
Pin local snapshot configs/lab/carbon_a_local_v1.json; local Transformers5 patch
recorded, no claim identical to current upstream main. Native per-base logits,
not token repetition. Do not silently use older teachers/carbon_a.py's synthetic
coordinate smoke as model output. Full gene decoding/evaluation/BUSCO use upstream
pipeline templates, not newly validated general backends. LoRA remains planned;
pseudo-target availability is not a completed distillation training run.
Mycena/Coccidioides stay development; Pseudomassariella/Desarmillaria unopened.
TRAIN artifacts require explicit JSON split=train; teacher confidence not truth.
Masked whole6mer N/tail positions; use valid_mask and rc_valid_mask appropriately.
New CLI reference metrics pool strands per record, unlike previous macro-strand
screen metrics: no direct apples-to-apples numerical substitution.
Own compact model next: verified TRAIN assembly/GFF and phase/boundary labels,
then one bounded structured pilot; do not launch broad new architecture sweeps.

<!-- GENE_BASIDIO_DATA_AND_CAPACITY_V7_08DEC -->
Latest docs/Gene_Basidio_Data_and_Capacity_v7.md; current program v8.
Three matched GPU0 arms completed300updates each. NewTRAIN5120windows/13groups,
Basidiomycota40% vs14.3%; original3584rows preserved. Mycena/Coccidioides remain
validation only. All786selected±2occurrences checked inside original AgaricusCDS;
new adapter raw!=0, original strict adapter unchanged. Desarmillaria and
Pseudomassariella labels unopened; exact64development-core matches absent in
TRAIN both orientations, but homology/assembly leakage not audited.
Compact3.855M new-data nativeF1 Cocc0.750974/Mycena0.446639 vs matched old-data
0.718892/0.387622. RC32F1 0.766313/0.454670. MycenaBrier slightly worse than
old-data control: do not claim all-metric win. ExtraFFN5.957M meanBrier0.089278
vs compact0.089362 (-0.095%), meanF1 lower. Keep compact as practical candidate;
expanded is formal meanBrier winner, retained separately. No Carbon victory.
Best/last preserved, standalone Apache2 research bundles exported, no upload.
Next: original TRAIN accession/assembly/GFF mapping, verified partial-aware
phase/boundary labels, then one bounded binary-vs-structured pilot. Do not use
Mycena phase labels as TRAIN. No further size sweeps without new evidence.
One seed/reused development/fixed updates are not convergence or unseen quality.

Historical v6 diagnosis and objective study follow; v7 data/capacity is newer.

<!-- GENE_DIAGNOSIS_AND_OBJECTIVE_PAIR_V6_08DEC -->
Latest docs/Gene_Diagnosis_and_Recipe_v6.md, current program v7.
User asked whether model/code/capacity is broken. No gross learning failure found
on the checked path: nine fixed metadata-selected TRAIN crops (one/genus) reached
trainF1.991240/Brier.003839 in100updates/12.75s with BCE and attention dropout off.
This is memorization only, not validation or proof4M suffices for broad genomics.
Probe-only weights are not promoted. Fixed probe objective source snapshot retained.

New error audit: v5-best Mycena labels8.90%positive vs predictions22.33%, AUROC.806,
AUPRC.214; v5-last AUROC.826/AUPRC.232. Posthoc threshold grid does not fix lowF1;
no thresholds adopted.95.6%Mycena-best FP farther128bp from binaryCDSswitches;
these are union-mask boundaries, not true gene/splice sites. Source coverage is
uneven: Clavispora16rows,Nematocida19,only Suillus512represents Basidiomycota14.3%.
Do not treat9genera or overlapping windows as9wellrepresented independent domains.

New reusable src/minimol/gene_objectives.py, old frozen losses unchanged. Proper-score
selection requires each-genus Brier no worse than initial and F1>=initial-0.01;
then minimum mean16kbBrier, parent fallback. Toy gradient test shows Dice changes
the constant Bernoulli probability optimum; not a universal proof Dice is bad.
Matched recipes configs/research/gene_recipe_bce_v6.json and bce_dice_v6.json:
same v5-last parent, nine-genusTRAIN, two dev cohorts,seed97,LR2e-4,batches64/32,
accum1,300updates,one GPU1 sequential,240s per arm. Only loss coefficient differs.
Both300updates complete~146.69/147.09s,peak~19.92GB. Bothbeststep300, CUDAreplay0.
BCE native16: CoccF1.693157/Brier.091252,Mycena.387023/.100903,meanBrier.096077.
Dice native16: Cocc.702596/.091737,Mycena.389754/.110688,meanBrier.101212.
BCE5.07%lower matched meanBrier but meanF1.006084lower; no uniform winner.
MycenaAUPRC.281447/.278870 vs parentlast.232336: extra training/newrecipe benefits
both arms, not solely removal of Dice. New classifier architecture remains3,855,006params.
Secondary32kbRC BCE CoccF1.703095/Mycena.415655; Dice.728537/.411665.
Keep old v5-best CoccRC.735046; no single newmodel best at every metric/mode.
CarbonA native references Cocc.990363/Mycena.981103, NOT beaten; unequal pretraining.
Both own inference bundles under artifacts/gene_diagnosis_v6/{bce,bce_dice}/bundle,
Apache2, tensor/sourceCPU parity exact. Probability-candidate choice BCE follows
predeclared criterion; Dice and older F1 candidates retained separately.

Next: improve TRAIN clade/assembly coverage (especially Basidiomycota), resolve
original TRAIN GFF and phase masks, convergence/representation assessment. Capacity
4M→6–8M needs a matched experiment; neither the tiny fit test nor one seed settles it.
Mycena/Coccidioides consumed development only; Pseudomassariella still unopened.
Old releases/registry unchanged, no uploads or own live training jobs.
Evidence artifacts/gene_diagnosis_v6/execution_report.json and assessment.json.

<!-- MYCENA_AND_TWO_COHORT_TRAINING_V5_08DEC -->
Latest report: docs/Mycena_Development_and_Multicohort_v5.md; current program v6.
Mycena development is now CONSUMED, not blind assessment. Thirty-two nonoverlapping
16kb scoring cores were frozen from input-only metadata across17accession prefixes;
checkpoints/code/threshold/modes frozen before labels. Exact forward/RC core
substrings absent anywhere in3584TRAIN windows, including unaligned starts.
No homology audit. Source is publisher TRAIN for Carbon-A, unequal pretraining.
Frozen v3 models transfer poorly: recurrent native16F1.281525, native32.299597,
RC32.287526; TRAIN-prior Brier.107649 better than recurrent RC32.143100.
Carbon-A native98kb F1.981103/Brier.002762 on same cores. No Carbon win.

All17prefixes and32fullwindows verified against one original RefSeq assembly
GCF_014461135.1, Mycena indigotica; not17independent genomes. Original FASTA and
packed source have0sequence mismatches; GFF unionCDS and packed labels have0
mismatched strand-bases across6291456labels. MD5/SHA receipts preserved.
Source paths/URLs/notices: configs/data/mycena_development_v1.json and
LICENSES/Mycena_Development_v1.md. Pseudomassariella remains metadata-only.
Local4state coding-phase development targets exported in reference_audit_v2:
0nonCDS,1/2/3codon positions along translation,255ignore; partial mask separate.
13735phase-consistent chains,13718mRNApartial. Strict first audit excluded partial
and retained17chains; v2 retains LOCAL phases of partial chains, not full-gene paths.
These targets are Mycena validation only, not phase training or7state decoder.

One new low-memory fit: configs/research/gene_multicohort_v5.json, same9genusTRAIN,
parent full recurrentv3,3,855,006params,seed53,freshAdamW1e-4. GPU1 had4GBfree;
physicalmicro4/2,accum6,effectivebatch24/12; meanmicroDice differs from globalDice.
240updates/1440microsteps completed106.25s,peak1.348GBallocated. Primaryselection now
mean native16kb F1 over Coccidioides+Mycena, tie meanBrier, parent fallback.
Bestupdate120: meanF1.495666→.526567,Cocc.709806→.710028,Mycena.281525→.343106.
Mycena nativeBrier WORSENED .149101→.154759; do not claim uniform improvement.
Secondary32kb RC F1Cocc.735046/Mycena.351729; native32Mycena.357616.
Best AND last weights/predictions saved; no full optimizer-resume snapshot.
Own inference bundle artifacts/gene_multicohort_v5/bundle,Apache2,export/sourceCPU
parity exact. Core model architecture unchanged; no phase heads trained.
Evidence artifacts/mycena_development_v1/execution_report.json plus training report.

Next: resolve TRAIN assemblies/GFF with the verified source mapping pattern; add
more Basidiomycota TRAIN diversity without merging Mycena intoTRAIN. Before a new
fit, predeclare F1 plus proper-score criteria; preserve best/last and both dev groups.
Then phase-aware TRAIN heads, partial-aware paths/intron-boundary targets and own
decoder. Reserved Pseudomassariella only after pipeline freeze. Old releases and
model registry unchanged; no public upload or remaining own training job.

<!-- GENE_CONTEXT_V3_AND_EXPANSION_V4_08DEC -->
Latest docs/Gene_Context_v3.md, docs/Gene_Expansion_v4.md and program v5.
Own residual sixmer64/BiGRU96x2/12-logit branch added without Carbon weights/code:
3,855,006 params. Zero-head starts exactly at full parent logits; base parameters preserved.
Frozen v3 pair: identical TRAIN1536, VAL32, seed41, crops, baseLR1e-4, 300steps,
batch48x16kb/24x32kb after GPU occupancy changed and64/32 admission failed BEFORE fit.
New branch LR1e-3: recipe-level comparison, not architecture-only. Control primary16kb
F1.707810/Brier.093718; recurrent .709806/.091754. Native32kb control.717659 > recurrent.712836.
Both beststep270, TRAIN diagnostic30 F1.799369/.800894; small architecture gain only.
Secondary fixed RC average on same weights/two passes: recurrent16kb .720115,
32kb .723037/Brier.085003; not independent test or selection criterion. Zero-branch
posttraining diagnostic16kb .702408,32kb .713534. Keep native/RC metrics distinct.
v3 GPU runtimes162.40/108.94s depend on external occupancy, no speed-win claim.
Bundles control_bundle/recurrent_bundle own safetensors+standalone code+Apache2,
tensor export and standalone CPU replay exact; CUDA checkpoint replay exact.
All under artifacts/gene_context_v3; old frozen v1/v2 sources unchanged.

v4 metadata-only bounded Range probes six source parts,878102bytes total; roles fixed
before labels: Pseudomassariella reserved_assessment_candidate, Mycena new_development_candidate;
four TRAIN shards add Trichoderma/Clavispora/Ilyonectria/Nematocida/Gilbertella/Suillus.
Only four TRAIN downloaded1248265682bytes; pointers/hashes/terms standalone manifest
configs/data/gene_expansion_downloads_v4.json works with minimol-data --manifest.
Reserved two files remain metadata-only; not independent-test-ready until assembly/homology audit.
All publisher TRAIN for Carbon-A, not unseen/matched pretraining. New ownTRAIN3584windows/9genera,
prepared data2; original1536 unchanged. Metadata/prefix/aligned16kb disjoint from oldVAL.
Sparse selection exposed old frozen v2 Arrow helper failure on empty index list;
v4 own helper skips empty batches, regression test; failed preparer snapshot/receipt kept,
only own partial arrays removed after hash/size receipt. Do not silently modify v2 recipe source.
v4 full-checkpoint continuation400steps,seed53,allLR1e-4,144.82s: best updated VALF1.694830
< parent.709806, selected beststep0. All selected tensors exact parent; no new model promoted.
Last unselected weights not saved; cannot assess their new-genus transfer retroactively.
v4 selected TRAIN diagnostic is parent on a new9genus cohort, not old3genus-comparable.
Independent cached metrics/code/data checks pass; no repeat RC inference or duplicate bundle
for identical fallback. Evidence artifacts/gene_expansion_v4/execution_report.json.
Next BEFORE more trials: new Mycena development with frozen crop coordinates; do not open
Pseudomassariella reserved assessment. Map assemblies/GFF, audit homology; save last+best
on next run and evaluate broader groups. Structured phase targets/own decoder still pending.
Carbon-A reference .990363, NOT beaten. Registry/old release unchanged, no uploads/live jobs.

<!-- GENE_MULTIGENUS_V2_08DEC -->
Current docs/Gene_Multigenus_v2.md and configs/research/minimol_gene_program_v4.json.
Own 3,497,170-parameter v1 checkpoint continued with fresh AdamW on 1536 metadata-selected
TRAIN windows (512 each Histoplasma/Fonsecaea/Knufia), unchanged 32 Coccidioides VAL.
Full taxonomy/accession prefixes and aligned 16kb chunks disjoint; no assembly/homology
holdout claim. All publisher TRAIN for Carbon-A. Source URLs/size/SHA/Xet/terms pinned in
configs/data/gene_multigenus_v2.json; raw downloads ignored. Mixed 16/32kb (batch32/16),
300 steps, seed23, lr2e-4, six-minute ceiling, actual109.73s on GPU1 with other jobs intact;
peak9.43GB allocated. Primary16kb F1.706091/Brier.096564 vs parent.687766/.101478;
secondary32kb same cores F1.713093/Brier.092053 vs parent32kb.669134/.100644.
Best step240 chosen by16kb VAL F1. Carbon-A98kb still.990363/.003608, not rerun or beaten.
Not causal ablation: extra learning, diversity and context jointly changed. BinaryCDS,
not full genes. First run failed exclusive progress writer at step48; corrected with test,
original config/source/logs retained, run2 restarted unchanged parent. Successful run2 report
and exact CUDA checkpoint replay plus independent sklearn cached metrics in
artifacts/gene_multigenus_v2. Own inference bundle safetensors/Apache2/export exact/CPU smoke.
121 selected checks pass, Ruff/hygiene index+worktree PASS, history not checked;
old release hash unchanged. No uploads, new public registry entries or live jobs.
Next: assembly/GFF provenance, broader pre-reserved validation/test, structured gene targets
and own decoder; no repeated tuning on consumed yeast or claims from overlapping windows.

<!-- GENE_WARMUP_ACTUAL_TRAINED_08DEC -->
Latest docs/Gene_Warmup_v1.md,programminimol_gene_program_v3.json. Real fromscratch3,497,170parameter binaryCDS model trained,notfullgene predictor. Local/dilated positionLayerNorm stem+4coarse256wide rotaryattention blocks+localrefinement,16384bp trainedcontext. Publisher TRAIN shards:512Histoplasma selectedTRwindows vs32Coccidioides developmentwindows;taxonomygroups and conservativeaccessionprefixesdisjoint,exactfullwindows/aligned16kbchunksdisjoint,notstrictgenefamily/assemblyindependentholdout. Bothsourcecorpora wereTRAINforCarbonA,notmatchedpretrainingexposure. CriticalrecordIDerratum: .166/.167 windowIDs overlap94208bp at4096stride;oldadapterdistinct_contigs32 meantdistinctrawrecordIDs,notindependentcontigs. Neverrowsplit these augmentations.
Actualinitial10epochs/80steps,seed11,profilebatches8/16/32/64 selected64(~18.76GBprofileallocated);F1.48266/Brier.13904,38.59s. Samearchitectureconvergencefollowup80epochs/freshAdamW3e-4,best75,F1.687766/Brier.101478;277.88s,total316.47within1200s originaltrainingcap. Samefixed0.5threshold/VALcriterion,no newtest. InitialGPU0thenitbecamebusy;onefollowupadmissionfailedbeforefit,logsretained;freeGPU1usedforfollowup/reference,otherjobsuntouched. No remaininglivejobaftercompletion. Bothcheckpoint predictionreplays exact0. Matched-source7merBrier.17572;nativeCarbonA98kb onidenticalcores F1.99036/Brier.003608;compact98kb extension F1.32539,notrecommendednativequality. ScopebinaryCDSnotgenemetrics,nonewsuperiority. Bundle artifacts/gene_warmup_v1/bundle ownsafetensors+source/card/Apache2,alltensorsexact,CPUproofseparate,noexactcrossdeviceclaim. Originalfrozenmodels/releases/registryunchanged,nopublicupload. Configsgene_warmup_v1/followup_v1 pinmodel/trainingcode;donoteditfrozenfilesfornewexperiments. Newrawvalidation source configs/data/gene_warmup_v1.json,explicitpaths/terms. NextmoreTRAINgenera+assemblymapping,mixed-context training,thenGFF/phaseheads/ownstructureddecoder. Evidence artifacts/gene_warmup_v1/execution_report.json.

<!-- CARBON_PUBLIC_TRAINING_DATA_07DEC -->
Latest docs/Carbon_Training_Data_v1.md; work order minimol_gene_program_v2.json. User explicitly reminded CarbonA/X training corpora. Actual public metadata verified: CarbonA currentbucket Parquet(notstale HDF5 descriptions), publisher Apache2;450fungitrainobjects listed in snapshot. DownloadedoneTRAINfungishard138529139bytes/3176windows, SHA25e56e6f10b562b09618fe0010e026a52c3c32568a14558240433391f5199911. CarbonXFineDNA pinned e918c3649ffc614684d10e46e1eb5ba41170e7f9, publisherApache2 withthird-partymidtermsretained; downloadedsequence_analysis SFT35922821bytes/7561dialogs,LFSsha exact. Standaloneexplicitindex configs/data/carbon_training_sources_v1.json workswith existingminimol-data --manifest; defaultaccessv3/catalogcounts/rightsweights unchanged.
New python -m minimol.carbon_training_data boundedTRAIN-only adapters verify receipt/hash/schema. Actual32fullwindowNPZ+metadata and128completeconversationJSONL(371assistantturns,templatekwargsretained) exports under artifacts/carbon_training_data_v1. SignedCDS[-1,0,1] kept raw; binary!=0 not>0/notignore-1,checkedagainstsourcegene_ratio. CurrentParquet hasrecord_id/taxaonomy/start/end,butnoassemblyID/fulltranscriptphasepaths;unionisoforms cannotbecome7statetargets. No randomoverlapwindowsplit;needcontig→assembly/provenance+RefSeqGFFforstructuredtraining. Oldyeast/evalnevermergedintoTRAIN. NoRLactoradded,newtrainingnotlaunched,no modelregistered/no publicupload. NewGeneprogramstatus TWO_PUBLIC_TRAIN_PILOTS_VERIFIED_STRUCTURED_GENE_TRAINING_NOT_READY; next realassemblygrouping/structuredtargets,thenarchitecture/profile/one20minscreen. Evidence artifacts/carbon_training_data_v1/execution_report.json. Rawcorpora/cards/metadataexportsignored; sourceURLs/noticesalreadyrecorded,no manualuserlicenseapprovalworkflow.

<!-- FULL_CHROMOSOME_GENE_COMPARISON_07DEC -->
Latest docs/Carbon_Gene_Pipeline_and_Compact_Model_Plan_v1.md; work order configs/research/minimol_gene_program_v1.json is PLANNED_TRAINING_NOT_READY, no trainednewGene model. Completed wholechrI NC_001133.9(230218bp,94referencegenes) authorCarbon-A pipeline and native1024bp compact tiling(301windows) fedthroughsameauthor transition/NumbaViterbi/confidence decoder. This is a hybrid,notownend-to-end. Carbon default0.1threshold geneF1.91803/exon.89796/base.98821; allgenes geneF1.90909. Hybrid gene/exonF1zero evenunfiltered,base.70497,authorlow-confidencewarningretained/nativegatefailed. Do not infer differentnucleargeneticcode; no tuning. IndependentGFFnucleotideTP/FP/FNreplayexact. Originalwrapperv1failedrelativepathafterCarboncompleted; v2reusesCarbonoutputs/retains600sseriesbudget,thenwarnedonhybrid. Separateassessor scoresflaggedoutputswithoutclearinggate. Originalcode/weights/vendorunchanged; copiedpipelineonlyignoredartifacts. CPUextensionGLIBCXXerrorfellbacktoauthorNumba reference; no systemlibchanges. Evidence artifacts/carbon_gene_pipeline_v2/assessment and artifacts/full_gene_comparison_07dec/execution_report.json. Newsrc/minimol/cds_tiling.py keepsnative1024bp widths andcoveredends. Newfourfiledataindex configs/data/carbon_yeast_gene_eval_v1.json is separatefromdefaultcatalog. No fits/publication. ProposedownGene initial5Mcap, fungalannotations, phase/boundaryheads,longcontext,ownstructureddecoder; requiresdata/implementation/admissionbeforetraining; consumedyeastnotfreshfinaltest. Do not promiseCarbon-Awin or claim149modelsincludesanuntrainedGene model.

<!-- GPU_VISIBILITY_AND_CARBON_LONG_CONTEXT_07DEC -->
Latest follow-up: docs/GPU_Context_and_Carbon_Long_Context_v1.md. Host GPUs are healthy; restricted context hides /dev/nvidia*. Host-capable execution sees CUDA and both cards. Do not infer driver failure from restricted nvidia-smi/torch. New read-only python -m minimol.gpu_diagnostics distinguishes context visibility; receipts artifacts/gpu_visibility_07dec. No driver/system changes. GPU0 only used; GPU1 busy and untouched.
Completed Carbon-A98,304bp native-head inference on same8consumed yeastcores, exactalignment/tokenframe. F1=1.0/Brier.00002572 vs our native1,024bp fixedCDSensemble F1.72648/Brier.14591 on12,192correlated interior labels. ShortGPUcontrol A F1.48102 unchanged fromCPU, so longcontext is keydiagnostic; not independent/SOTA/full-gene-pipeline evaluation. Optional98kb feed toourCNN is outside public1024bpcontract and exploratory, not canonicalcomparison. No fits/calibration/prompts/testHPO. Code scripts/benchmark_carbon_long_context_v1.py and benchmark_carbon_context_controls_v1.py; results artifacts/carbon_long_context_v1; summary artifacts/gpu_long_context_07dec/execution_report.json. Current followup configs/research/carbon_native_followup_v2.json. Preserve shortCPU evidence and old release archives/weights. Next full gene/exon pipeline and broader frozen assembly/context comparison. No automatic upload.

<!-- CARBON_NATIVE_CPU_DIAGNOSTICS_07DEC -->
User requested actual local Carbon-X and Carbon-A benchmarking. docs/Carbon_Native_CDS_Diagnostic_v1.md; scripts/benchmark_carbon_cds_v1.py and prepare_carbon_yeast_v1.py. Both actual models executed onCPU(BF16,8threads), no new fits/adaptation. GPU unavailable bynvidia-smi andtorch. Two8-window/16point-question collections: existing bacterialvalidation(domain-mismatchforCarbon-A eukaryote head) and author-documentedyeast eval/seen example GCF_000146045.2. Yeastpointaccuracy CarbonA12/16,ourfixedCDSensemble11/16,CarbonX10/16;XallNo/majority-only,balancedaccuracy.5. DensenucleotideF1 own.72144vsA.48102 onshort1020bpinputs,NOT full98kb authorpipeline/SOTA/independentsuperiority. Allpredictionspersistedbeforeassessmentlabelsdecoded;yeastreferenceNPZ preparedbeforeinference,notblind. No prompt/threshold/calibrationtuning. Source data urls/hashes/terms snapshot configs/data/carbon_yeast_eval_v1.json,rawdataignored;notdefaultcatalogcountchangeorApachedatarelicense. Receipts artifacts/carbon_cds_diagnostic_v1,artifacts/carbon_yeast_diagnostic_v2/benchmark,artifacts/carbon_comparison_07dec/execution_report.json. Abortedyeastv1 preparation retained(softmaskedFASTA parserrejection);v2uppercasesbaseswithoutcoordinatechange. Need realnative longcontext/gene-decoding and broaderfrozenmatchedcomparisons beforequalityclaims. ExistingMPRApilot/releases/scientificmodules/weightsunchanged. No automaticpublicupload.

<!-- RESEARCH_AGENT_CHALLENGES_07DEC -->
Queuev42: docs/Agent_Challenge_Benchmark_v1.md; python -m minimol.agent_benchmark prepare/start/grade. Fourteen public artifact-graded tasks: six native RNA inference, two bundle contracts, two scientific-evidence diagnoses, annotation/units diagnosis, local data discovery, actual CYP535 TRAIN/VAL three-control training and immutable reproduction. Agent workspace excludes goldens and test CSV; operator evaluator has answer/reference arrays. Grading compares arrays/splits/validation outputs/recipe and ancestry, not self-reported metrics. Scripted smoke is not independent external-agent acceptance; costs/tokens remain unmeasured. Current source addition is after frozen releasev2: old archive/wheel/source snapshot stay unchanged, not silently rebuilt. Numerical model modules, own weights and consumed tests remain fixed. Receipts under artifacts/agent_benchmark_v1; inspect actual execution report. No automatic public upload.

<!-- UNIFIED_RELEASE_V2_07DEC -->
Unified local release program: docs/Unified_Release_v2.md, bilingual Unified_Release_Install_v2, configs/research/release_candidate_v2.json, queuev41. New builder/bootstrap/source-export scan and minimol-release-demo integrate oldkit9+CYP12+MRL2+stability4=27nativeconfigurations,not27independentmodels. Unique source/kit/cyp/mrna/stability/examples/evidence/cyp-data archive roots; attributedRNA VALinputs andgoldenpredictions, notexperimentalRNAanswers. CYPdata separate andincludespreviouslyconsumedbenchmarktargets. No rawRNAtrain tables,Git history orlocaldatabases incodeexport. Runtimewheel allPythonmodules/entrypoints mustmatch exportedsource. Originalv1assets and frozenmodelcode/weights remainunchanged. Actualbuild/unpack/installedverification receipts belong under artifacts/release_candidate_v2 and artifacts/clean_runtime_v1; inspect them before claiming execution PASS. Source-exporthygiene checks everyexportfile andabsenceofGit;doesnotclearoriginalrepositoryhistory. No automaticpublicupload. Scientificquality/independentexternalagent/user limits unchanged; newdemo is API/replayverification, nottraining/testevaluation.

<!-- RNA_AGENT_WORKFLOWS_07DEC -->
Latest queuev40; docs/Agent_RNA_Workflows_v1.md. Added16typed routes,295total: dataset.index/available/show/verify/fetch, RNA bundle/input-schema inspection, native replay, Sugimoto/stability single+ensemble inference, frozen prepare/controls/train routes. Dataset terms/paths alreadyrecorded; metadata-only/missing/mismatched data verification is INCOMPLETE/nonzero. Stdlib bundleinspection neverdeserializestensors. Dataset defaultindexaccessv3 is pinned as implicit sessioninput; indexchangesstoprun evenwithsource-ID-only request. Existingfrozennumericalmodules/weightsunchanged.
Two real scriptedcheckoutsessionplans session_rna_stability_native_v1.json(16jobs) andsession_mrna_native_v1.json(7jobs) completed23/23, all6predictionreplays exact0; resume createsnoduplicateattempts. One actual typedMRLseed11TRAIN/VALreproduction completed30epochs/best20 in8.5s, allweights/1450VALpredictions/checkpointSHA exactoriginal. This isoneverificationfit,nonewrecipe/model/qualityclaim; no newtesttargetdecoding. Installedwheel adapters passed20CLIchecks includingcorrectmissingdatafailure; sourcecheckout/data opensblocked, priorcleanCPUdepsreused,notnewresolver. Completeinstalledsessionrunnerwasnotexercised. Acceptance artifacts/rna_agent_workflows_v1/acceptance.json. Not independentexternalLLMagent/user acceptance. Models149logical/sourcecatalog58 unchanged,ownweightpolicyv11. Next: localRCv2 integrates separateMRL/stabilitypackages with latestsource/runtime/safeunpacking;preserveoldRCv1 andallconsumedtestgates. No automaticpublicupload/historyrewrite. EarlierRNAqualitygainsandnegativePERSISTtransferunchanged.

<!-- RNA_STABILITY_SHARED_TWO_SPECIES_07DEC -->
Latest queuev39, sourcecatalogv27/58, accessv3/158paths/20directfiles/44locallydata-bearing sources, registryv46/149logicalentries, ownweightpolicyv11.
Completed new Saluki2022 CC-BY4 human/mouse aggregatePC1 task, NOT hours/MRL/cell-specific/authorSalukibenchmark. Source26662rows→inputQC26602; jointcasefoldgenes+same-role nonemptyregion groups acrossspecies, notfullorthology. Human9020TR/1996VAL/1889TEST;mouse9574TR/2107VAL/2016TEST. FreshsharedregionCNN+codon/spliceannotationbranch+speciesFiLM2heads:24762params single/74286fixed3seedmean servingbothcontexts vs148572for2separateensembles. Ninefreshfits all30epochs,batch512,CPU2threads,total102.4s; no pretrainedauthorweights. VALmacro1.397%gain passedfrozendevgate; all9checkpoint/control/normalizerreplays exact0. Testpredictionspersistedwhilealltargetdecodersblocked; then3905rows/2350groups assessedonce. PrimarymacroMAE.59626822vs.60385069,1.2557%gain,CI95[-.01116650,-.00399928],gatePASS. HumanMAE.58219943vs.59166090;mouse.60838246vs.61407087. Humansecondary97.5%CIbelow0;mousecrosses0,NOTseparatelyconfirmed. Everytestprediction/metric/groupinterval replay exact;holdoutCONSUMED/noHPO. Nativeinferencebundle347212bytes,threeownApache2tensors;sourceCCBY4; newminimol-rna-stabilityCLI requires explicitspeciesPC1context+realbinarysplicetrack. Two newlogicalregistrymodes share3tensors. Docs/RNA_Stability_v1.md; protocols rna_stability_v1.json/rna_stability_assessment_v1.json. Do not edit frozennewnumericalmodules. Separatelocalasset,old9profilekit/releasecandidateunchanged,no publicupload. PreservepreviousnegativeSugimoto→PERSISTtransfer andoriginalSugimotowithin-study gain. Newstudy/assay ormatchedpublishedsplit comparison neededforbroaderqualityclaim.

<!-- FULL_CONTEXT_RNA_TRANSFER_07DEC -->
Latest queuev38; docs/RNA_Context_Transfer_v1.md and frozen configs/research/mrna_transfer_v1.json.
Zero new fits: all3Sugimoto checkpoints, fixedensemble, originalTRAIN normalization and3controls transferred to203PERSIST inputs. No exact fullsource/regionTRAIN overlaps. Same-role region graph has2groups,largest202; formalindependentconfirmation NO-GO. EnsembleSpearman−.141111 vsET+.103573; meanprediction4.901515 vsmeanlabel1.520136, rawMAE3.381379vsET2.974541,notcommensurate-assay superiority. Prediction-before-target guard PASS; all7freshprediction/cachedmetric replays exact0. PublicSugimoto contextguard unchanged. PERSISTcohort nowconsumed,notfreshholdoutforHPO/calibration. OriginalSugimoto11.33%within-study gain unchanged. Next: newmeasuredstudy with recordedcell/chemistry/assay/scale metadata and disconnectedgroups; boundedcontext-conditioned/endpoint-head candidate onlyafterTRAIN/devadmission. Separatezero-shotfromsupport/queryadaptation. No newweights/releaseprofiles/publicupload fromthisdiagnostic. Historicalpendingtransferwordingbelow superseded.

<!-- FULL_CONTEXT_RNA_TRAINED_07DEC -->
Current docs/Full_Context_RNA_v1.md; queuev37,registryv45,ownweightpolicyv10. New Sugimoto observedregion task,NOTold-eGFP-confirmation. 20633params single /61899fixedmean. INPUTQC9278/11693 records,split6488TRAIN/1450VAL/1340TEST,groups4472/964/941; gene+same-role exactnonempty region firewall,publicpreviewgenes forcedTRAIN. Frozen16bin3mermaps allobservedregions,shared24channelCNN; sameflatfeatures controls median/Ridge/ExtraTrees. Three fresh CPU2thread fits30epochs each; selectedVALepochs20/20/21;total18.8s fits. Explicit uint32Parquetlabel seal selectsTR/VAL beforefloatview; TESTfloats decodedonlyafterfixedpredictions,then Arrowdecoder independentlyverifiedbits. TESTensembleMAE.67234315 vs VAL-selectedET.75826016,11.33%lower,paired2000groupCI[-.11046468,-.06322746]. Allsinglespointbetter; no retuningnowtestconsumed. Cachedmetrics+CIverificationPASS; raw-regionbundle single/ensembleVALparity0; ownApache2tensor277469bytebundle. No literatureSOTA/independentlab/clinicalclaim. Frozenmrna modules tiedtoprotocol/bundles;extendbynewversion. OldRNAweights/sourceassays unchanged.

<!-- EXTERNAL_RNA_INPUT_AUDIT_07DEC -->
Latest docs/RNA_External_Data_v1.md; queuev36; sourcecatalogv26/56; dataaccessv2/156paths/18directfiles/42locallydata-bearing sources. Downloaded exact HF LFS objects: PERSIST203 and Sugimoto11693, CC-BY4 terms recorded, original studies not Sample2019. Input-only audit excludes targetcolumns: Persist122length50rows allONEUTR; Sugimoto9278complete-markerinputs/2415notadmitted(1761nocodingmarkers,654terminalincompletecodon),30length25/50rows=28distinctUTRs. Different full-mRNA/cell/reporter context, no compatible confirmation cohort; DO NOT crop/relabel contexts or count122sameUTRas122independenttests. Public HF viewer incidental few target previews disclosed; not strictlyblind. No modelcalls/fits/targetmetrics. New full-context pilot plan configs/research/rna_full_context_pilot_v1.json is separate task, backend unimplemented. Old37k/reference weights/tests unchanged; frozen independent confirmation remainsNOTACHIEVED. Network access required outside default DNS sandbox and publicfile fetch succeeded; do not keep reporting all upstream data inaccessible.

<!-- RELEASE_RESOURCE_AND_BOOTSTRAP_07DEC -->
CPU_Performance_v1.md / Release_Preview_v1.md. New minimol-benchmark:21 shipped profile modes, fresh CPU worker each, batch1/32, warmup2/repeats10, model/input hashes, nativeAPIwall/CPU timing and whole-process high-waterRSS. Repeated illustrative inputs, no independentquality/competitorspeed/tailSLA claim. RNAFP16storage didnotimprovelatency in thisrun. Local evidence artifacts/cpu_performance_v1/native. New scripts/build_release_candidate_v1.py and stdlib-only scripts/verify_release_v1.py assemble/verify/unpack separate source/data/weights/wheel; no historyrewrite/upload. Candidate directory artifacts/release_candidate_v1/preview. Dataasset only6CYP, NOTall54catalogentries orRNA/GB1train. Scientificcohort/externaluser/agentvalidation/publichosting remainpending; no labelsread/fits/modelchanges thisstage.

<!-- USER_CSV_LAB_AND_JOURNAL_06DEC -->
New minimol-lab inspect/train/predict/runs/compare/reproduce. docs/CSV_Lab_v1.md. User CSV: numeric or molecular features; regression/binary; fixed constant/linear/ExtraTrees comparison selected on validation only. Identity/scaffold/user connected groups; explicit train/validation accepted, no test rows. TRAIN-only normalization, numeric NPZ/JSON bundles, export parity, immutable run payloads and filesystem journal. Real technical integrations: CYP3A4substrate535 and AqSolDB7985 TRAIN/VALrows, no archivedtest scoring. Isolated wheel exact prediction replay bothtasks + journal + incompatibility + fresh binary reproduction PASS; matching threadpoolctl3.6.0 copied into newsite, old clean CPU environment unchanged. 117 relevant tests PASS. No new release neural model, independent quality gain, public upload or external-user acceptance. Numerical CSV modules now bound by model checksums; preserve oldruns when extending. Existing scientific queuev35 remains pending independent cohorts and external pilots.

<!-- EXPLICIT_DATA_PATHS_06DEC -->
User-facing data access is explicit paths/download URLs with terms already recorded, not a manual review workflow. DATASETS.md + configs/data/access_v1.json cover54 source/task IDs,154 file paths. minimol-data list/show/verify/fetch; --available checks actual local data, report-only entries do not count. Localverification153MATCH/1MISSING(rawGB1mixedshard);40sources have actual data;16directfiles have HTTPS+SHA256. Cached retrieval verified; newnetworkretrieval unverified due DNS. Existing source-policy limitations remain metadata, never silently cleared or delegated as user approval. No uploads/newfits/labeldecoding.

<!-- FIRST_RUN_CPU_DEMO_06DEC -->
First-run guide docs/First_Run_v1.md. New minimol-demo doctor/run CLI: metadata check and local CPU inference, no downloads/fits/test-label scoring. All9kit profiles +12CYP single/ensemble modes PASS; new wheel isolated replay matches21 prediction file hashes exactly, original checkout/data opens blocked. Dependencies reused from previous clean CPU install, not new resolver proof. Artifact receipts artifacts/onboarding_v1; external-user acceptance and independent biological confirmation remain pending. Current scientific queue remains v35.

<!-- RELEASE_CANDIDATE_CYP_CLEAN_CPU_06DEC -->
Current evidence docs/Release_Candidate_Evidence_v1.md; queue configs/research/bio_next_stage_v35.json; registry model_series_v44.json; own-weight policy v9. Six CYP endpoints, 18 fresh scientific models, 3 technical CPU replay fits. 7917 test rows consumed; 4 point gains vs ExtraTrees, ZERO adjusted positive gains, CYP2D6 inhibition adjusted loss. No test tuning. Real 35-package isolated CPU install: 15 CLI profiles exact parity; restored data manifest exact and test-label reads blocked during replay training. Separate Git-free source and attributed CC-BY data assets. Original history remains blocked by historical :memory:.ses; do not push it. Independent cohort, external-user and agent end-to-end evidence still pending. Older sections below are historical.

<!-- UNIFIED_RESEARCH_KIT_NINE_PROFILES_06DEC -->
Latest docs/Research_Kit_v2.md;releaseprogramconfigs/research/release_series_v8.json;
executiondocs/Release_Series_Execution_Plan_v8.md;queuebio_next_stage_v34.json.
Defaults sourcesv25/54TASKentries,registryv43/133logical/129manifestverified/
4plannedunchanged;coveragev27/15domains,271typedoperations. Notreleasedmodelcounts.
Headerretry artifacts/rna_context_review_v1/headers_retry_agent_run/review/report.json
againINCOMPLETE_NO_TRAINING_DATA/NETWORK_TIMEOUT,0headers/0HTTPbytes,NOnewdata/fits.
No moreautomaticretries thisstage. Newcell/leaderassessmentblockedonactualsource,
UTRIDs/schema/replicate/readQC+overlap;publicRNAcontextnotexpanded.
Completedindependentpriority0work:unifiedruntime_v2 and localresearchkitv2.
9PROFILES/4TASKS/7PAYLOADS,NOT9newmodels/qualitywins. Solv single/ensemble,
BBBsingle,GB1single/ensemble,RNAFP32single/ensemble,RNAFP16single/ensemble.
FourRNAprofilesSHAREtwopayloads;singlefixed11active37153,stored111459;
ensemble11/29/47active111459. AllRNAcomputeFP32CPU,FP16storageonly.
No task-crossing averages,Q8/mixedpromotion,modelweightschanges,newfit/testmetrics.
CLI minimol-predict-v2 KIT --profile ID --input JSON [--out JSON].
API minimol.runtime_v2.load_profile(KIT,ID).predict(records).
Standalonebundleload also supported;standaloneRNA--singlefixed11 only;
profilealreadyfixesseedselection,do not combine --profile and --single.
Typedinputcontractsseparate:SMILES,exactGB1assay,RNAexplicitHEK293T/eGFP/
unmodified_U/random-end25/50ACGT. Unknownschemas/mixedstorage/othercellsrejected.
Archive artifacts/research_kit_v2/build_agent_run/release/minimol-research-kit-v2.tar.gz,
12214727bytes,SHA4abb765adba02611bd8b38e2e9916fd456cc1b286e1cb37c2f7af4b9816a706f.
Directory release/kit. 74payloadfiles+kitmanifest. Exactlicensedown tensorbindings,
source-notices/cards/examples/runtimewheel,no raw/train/VAL/test/optimizerpayload.
BBBnormalization.npz isrequirednormalizer,notdata. RNAcopyallowlistexact8files,
noextra sourcefiles/symlinks;reviewednewdocsMDonly. Sevenpolicybindings verified;
sameApache2policyv8+oldv1,NOTblanketclearance. Previousfiveprofilekituntouched.
Build/report.json;verify_agent_run/verification/report.json PASSarchive+profiles.
Installedproof artifacts/research_kit_v2/installed_agent_run/acceptance.json:
PASS9CLI+PythonAPI,allmaxerrors0,cleanvenvnoneditable,originalcheckout/dataopens
blockedviaaudithook. Dependenciesexplicitlyreused;NOTfreshresolver/OSmatrixproof.
Examplesillustrativeinputs,NOTnewbioqualityevaluation. Agenttoolreceiptsexercised
runtime.v2.predict onRNAfixed11 andSolvsingle. Newtools release.kit.v2.build,
.verify,.installed.check,runtime.v2.predict. Newsourcecode/protocol FROZEN;
versionforfuture numericalchanges. Verifiedwheel retained,2intermediatebuildsremoved.
Solv/GB1archiveclaims unchanged;BBBsuperiorityUNCONFIRMED;RNAFP32N50gain2.918%
vsourlocalreference/N25tie;RNAFP16VALprecisiononly,NOTnewtestgain. Newkitdoesnot
closeall15domains,broaderML/LLM/VLMtaskqualityremainqueue.15TDCholdsremain.
Releaseprogramv8stagesrewrittenaroundfinishedkit+newcohortrequirements;stale
untrainedRNA/reservedunreadtest/BBBpendingfirstsplit wording no longer current.
IMMEDIATENEXT:canonicalbinaryAUROC/APcontract for six explicitlylicensedCYP
endpoints. Legacylogisticfitsaredevelopmentonly,notcanonicaltest. Verifyactual
source-lock/TRAIN/VAL/entityoverlap/primarymetrics beforebounded3seed neural+
controlfitting;freeze beforetest. AP=average_precision_score,nottrapezoidPRarea.
Do notspendeachturnretryingunchangedRNAdependency. Broadernewreviewedcohorts
remainqueue,notmoreprecisionsearch/HPOonconsumedtest. Keepallfrozenweights.
Publicupload/pushseparate;NOhistoryrewrite,existing:memory:.sesissuepersists.
NoGPUjobstarted/noactor/REINFORCE.

<!-- RNA_PRECISION_STORAGE_AND_NEW_CELL_SOURCE_06DEC -->
Historical entry below; next kit/source-retry stage above extends it.
Latest docs/RNA_Storage_and_Cell_Transfer_v1.md;queueconfigs/research/bio_next_stage_v33.json.
Defaults sourcesv25/54TASKentries(not54uniquepapers/readydatasets),registryv43/
133logical/129manifestverified/4planned,coveragev26/15domains;267typedtools.
Two newregistryentries are storagevariants,same37153single/111459ensemble,
NOTnewarchitectures/fits. FP32parentbundle/test/results unchanged.
FixedallQ8post-trainingstorage:135351vs461160tensorbytes,.2935ratio,
allMAEgatespassBUTindividualseedp99predictiondriftupto.083392MRL>.05:
FAILretained artifacts/rna_castillo_q8_v1/build_agent_run/package/report.json.
Q8verifierPASSmeanscorrectrecomputation,NOTacceptance. PublicQ8predictrejectsFAIL.
ThenBEFOREnewcomputationsfixedtwoformatsFP16andQ8Conv+FP16Linear,all31612VAL,
all3seeds+fixedmean,bothN25/N50. SameMAEdegradation<=.5%/p99drift<=.05limits;
lessaggressivestoragesize<=65%parent. No newtest/transferlabels,calibrationorfit.
Mixed210831bytesratio.4572failsindividualseedtails,p99upto.083023. Keepnegative.
FP16PASS:241203vs461160tensorbytes/1.912xsmaller;wholebundle261557vs475963bytes.
FiveConv/LinearmatricesFP16,bias/norm/gatesFP32;decodeandcomputeFP32CPU.
NoINT8compute/reducedliveRAM/latencyclaim. Maxseed/cohortrelativeMAEdegradation
.004581%,maxp99drift.001494MRL. EnsembleVALMAE.48720977vs.48721065FP32;
roundingdifferenceNOTnewqualitywin. Compressed-modeltestNOTscored;parent2.918%
N50testgainmustNOTbeautomaticallyreportedasmeasuredFP16testgain.
SelectedbyallgatesTHENsmallestbytes;notpickbestseed/MAE. No moreprecisionsearch.
Study artifacts/rna_castillo_storage_v1/build_agent_run/study/report.json;
verifier verify_agent_run/verification/report.json,payloadreconstructionexact,
32VAL/model/formatreplay. Bundle study/fp16/bundle,ownweightsmodel_weights_v8
Apache2,sourceCCBY4unchanged. CLI minimol-rna-castillo-storage BUNDLE --input JSON
--out JSON [--single];fixed11or11/29/47mean. SameHEK-onlyexactcontext,25/50ACGT.
Installedwheeloutsidecheckoutsingle/ensemble/CLIexact;failedQ8/mixed/corruptweight
refused;NOresearchmodulesimported. Existingvenvdepsreused,notfreshresolver.
Newtools rna.castillo.q8.build/.verify/.predict and .storage.build/.verify/.predict.
Codecs/researchnumerics/runtime/protocols FROZEN;versionfor numericalchanges.
Newcellcandidatefromprimarypaper:fixed25leader+50variableeGFP/MRL,HepG2/Tcells,
samegroupNOTindependentlab,differentcellANDleader. NeedactualUTRIDs/schema/
replicates/readQC andoverlapwithallnewmodelinputs;oldSample2019relatedinputs
mustbedisclosed. PublicHEK-onlyruntime stillrejectsnewcells;do notfakecontext.
Authorrecord11398662CCBY4stillvalid;NOnewtableacquired. AdhocAPIanddownloadURL
requests timedout. Dedicatedrna.context.headers frozen40000HTTPbytebudget,
cachedZIPdirectory,3figure1CSVheaders,5/8stimeouts,nooutcomedecode/fulltable.
Run artifacts/rna_context_review_v1/headers_agent_run/review/report.json:
INCOMPLETE_NO_TRAINING_DATA/NETWORK_TIMEOUT,0headers/0HTTPbytes/0fits.
RunnerSUCCEEDEDonlyreceiptwritten,NOTdatasetready. NoCRC/fullarchiveMD5verified
byheaderreads. Sourcecatalognewfixed_end_cellsentryREVIEW_REQUIRED;oldrandom-end
entrynotesrepaired:reserved22844testCONSUMED,notunread. Noautomaticretryafterreceipt.
NEXT:retryheaderreviewwhenreachable/explicitnewrun,confirmactualschemaandinput
identity,thenfreezeall6FP32models/crosscell+crossleaderassessmentBEFORElabels.
NoHPOonconsumedtest/transfer. Otherdomainsqueuepreserved. NoGPUjobstarted.
No upload/push/historyrewrite;existingstaged:memory:.sesdeletionpreserved.

<!-- RNA_CASTILLO_FRESH_TEST_AND_PORTABLE_MODEL_06DEC -->
Historical entry below; new storage/source-review stage above extends it.
Latest docs/RNA_Castillo_Fresh_Models_v1.md;queueconfigs/research/bio_next_stage_v32.json.
Defaults sourcesv24/53 unchanged,registryv42/131logical/127verified/4planned,
coveragev25/15domains;260typedoperations,not260models/releases. Verify current pins.
Six NEW-only fresh Xavier fits:37153gated/474681reference,seeds11/29/47,30epochs,
same126595TRAIN/31612VAL,Adam.001,MSEstandardizedTRAINtarget,batch1024,clip5.
NewCCBY4sourceonly;NO Sample2019data/weights/teacher,NO transferlabels.
Exact25/50nt,rightalignment,valid-positionGN. Removeunused100ntheadpositions.
Synthetic-only batch/kernel profile;densezeroexpansionofdilatedweights andlength
buckets preserve outputs/gradients. Actual30epochs13.2scompact/48.7sreference.
Compactbest29/30,reference10/11/12;frozennewdevelopmentcontinuation3compactto90,
NOresetAdam/RNG/scaler,best49/49/45. Allseedspreserved. Unequal90vs30updates,
bothbestVAL. Wholefit/VALtimers265.44s,GPU0only,allfinished,noactiveGPUtrain.
Initial30epochVALensemble.499336vs.496307;continued.487211vs.496307.
AFTERallmodelscompleted,andBEFOREfuturetestMRLnumericdecode,prospective
configs/research/rna_castillo_fresh_test_v1.jsonlockedall6models/primaryN50.
All22844predictionssavedfirst;thenfuturetestdecodedONCE;cachedverifierPASS.
Futuretest is now CONSUMED,notreserved/unread. DO NOT use it for new HPO.
PrimaryN5014993rows/14945suffixgroups:ensemble.5179868943vs.5335560999MAE,
2.918%lower;deltaCI[-.0199256984,-.0108058566]. AllsingleMAEseedpairswinN50.
SecondaryN257851:MAE.4330339112vs.4329527180,CIcrosses0:NOTsuperior.
Single37153vs474681;fixed3ensemble111459vs1424043,both12.78xsmaller.
Sameexperiment/context/group,NOTindependentlab/SOTA/publishedauthorweights;
reference is ours. ConditionalCI,sequence-derivedsuffixgroupsnotgenes.
Test artifacts/rna_castillo_fresh_test_v1/{assess_agent_run/assessment,
verify_agent_run/verification}/report.json. Originalall-inputoldassessorstillNEVERrun.
Newbundle artifacts/rna_castillo_bundle_v1/build_agent_run/package/bundle.
Native runtime rna_castillo_inference.pyimportsNOresearch/datahelpers;
exact25/50ACGT+explicitHEK293T/eGFP/unmodified_U/CastilloHair2024_fully_random_end.
CLI minimol-rna-castillo predict BUNDLE --input JSON --out JSON [--single].
--single usesfixed11;default11/29/47mean. Native32VALerror<=8.24e-7;
installedwheeloutsidecheckoutsingle/ensemble/CLIexact;existingvenvdeps reused,
notfreshresolver. NewownApache2tensors hashlistedmodel_weights_v7;
sourceCCBY4notrelicensed,oldRNAweightsstillLOCAL_USE. Fiveprofilekitunchanged.
Tools rna.castillo.train/.continue/.train.verify/.continue.verify;
.fresh.predict/.fresh.assess/.fresh.verify/.bundle.build/.native.predict.
Newnumericmodulesandruntime/protocols FROZEN;versionfornewnumericalchanges.
NEXT:newreviewedRNAcontext/lab/chemistrytransfer;reusecurrentpackage,notmore
HPOonconsumedtest. Otherdomainsqueuepreserved. Publicupload/pushseparate.
Currentindex/worktreehygienePASS;historyFAILexisting:memory:.ses.Stageddeletion
doesNOTclearhistoricalblob;preserveexistingdeletion,nohistoryrewritedone.

<!-- RNA_CASTILLO_NEW_SOURCE_AND_RESERVED_TEST_06DEC -->
Historical entry below; superseded by fresh-training/test stage above.
Latest docs/RNA_Castillo_Transfer_and_Data_v1.md;queueconfigs/research/bio_next_stage_v31.json.
Defaults sourcesv24/53,registryv41/123logical/119verified/4planned,
coveragev24/15domains/PASS0pinfailures;251typedtools,notreleasedmodels.
Author DATA Zenodo11398662explicitCCBY4. OnlyFigS13/S14CSV acquired byHTTPrange,
rawdata/raw/rna_castillo2024_v1;transfer34874916bytes,raw98977905bytes.
ZIPmemberCRC32+localSHA256verified;fullarchivepublisherMD5NOTverified. No fullZIP/
authorcode/weights/editing-outcome data. N25/N50newrandom-end,eGFP/HEK293T,
unmodifiedUperstudy,DIFFERENTleader. Samegroup,NOTindependentlab.
Outcome-blindinputaudit1,350,848rows,1903invalidACGT,readQC>=100eachN25rep/N50,
remaining76965N25/148689N50. Suffix25Hamming1groupsbeforeQC;old435/436/443
UTR/mother+4084997inputs excluded,0directpriorneighbors. Notgene/globalhomologyproof.
BEFORE ANY MRLdecode,prospectiveamendment allocated20%transfer/70%dev/10%futuretest
bygroup-onlyhash. PartitionreadsNOmodelpredictions/targets. Originalall-input
assessment_v1 was NEVER run;preservepredcodehash butDO NOT invoke old
research_rna_castillo_eval.assess(allinputs). Currentrna.castillo.assess routesv2
research_rna_castillo_assess andrequiresallocatedtransferconfig only.
SixunchangedoldRNAmodels,seeds11/29/47,bothfamilies predictedALL225654inputs
BEFORElabels. No fakeoldassay_id,scalerrefit,calibration,newfit. GPU0~151.2s,
32CPUreplay/model/cohort,max1.534e-6. NewprimaryN50transfer29451:own188259ensemble
MAE.830450vsreference2144043 .831194;deltaCI[-.003033,.001513]crosses0,
PRIMARY SUPERIORITY NOTCONFIRMED. N25secondary15152:MAE.772873vs.781066,
CI[-.010709,-.005778];notallseedpairs/rhometricsbetter. Notindependentlab/SOTA.
Assessment artifacts/rna_castillo_eval_v2/assess_agent_run/assessment/report.json;
verifierrecomputedmetrics/CIfromcachedtransferlabels,notraw/dev/futuretest.
Transfer44603CONSUMED. NewCCBY-onlydevelopment158207 nowprepared into
TRAIN126595/VAL31612,groupdisjoint;artifacts/rna_castillo_training_v1/
prepare_agent_run/data. N25authorMRL_avg/N50MRL,finiteexclusions0.
Futuretest22844 INPUTSONLY,labelsUNMATERIALIZED andNOTNUMERICALLYDECODED/scored.
RawCSVhasallvaluesastext;logicalquarantine,NOTsecuritysandbox. Actualfuture
inputs/oldpredictionsknown,notfutureMRL. Loaderblocksfuturetest. Testsassert
numericdecodingonlypermittedroles withsentinelsinwithheldrows.
NewhelpersRNAcastillo{source,inputs,partition,eval,assess,data} FROZEN;newversion
for numericalchanges. ExistingRNAweightsremainLOCAL_USE;newCCBY4doesNOTclear
oldSample2019trainingrights/publication. No newweights/relicensing/upload.
NEXT:implementboundedNEW-ONLYfrom-scratch63k/714k matchedtrainer using newdata.load,
notoldmasked/pretraineddataschema/weights. Samefitdata/scaler/budget;validationonly,
full-epoch eligibility,durablecheckpoints. Futuretestonlyafterfixedcompletedmodels
andprospectivepredict-before-targetslock. Transferalreadyconsumed. Otherdomains
remainopen;fiveprofilekitunchanged. NoactiveGPUjob. Noactor/REINFORCE.

<!-- MIXTURE_TINY_DESCRIPTOR_MODEL_04DEC -->
Текущий отчёт: docs/MixtureSol_Descriptor_v1.md. Очередь: configs/research/bio_next_stage_v30.json.
Defaults sourcesv23/52, registryv40/123logical/119verified/4planned,
coveragev23/15domains/PASS0pinfailures;243typedtools. Это не число релизов.
Проверены два tiny35descriptor рецепта, 3 прежних TRAIN-fold, seed11/29:
12CVfits, Ridge10/control и прежний matchedET. Отдельная family-calibration
выбирает эпоху; оба нормализатора только coreTRAIN. Все строки проходят эпоху.
Контроль выбран заданным правилом до NNfit: ETmeanfoldMAE.755880,Ridge.796287.
MLP6785params meanfoldMAE.757534, familymacro.787110vs.748582, worstfold4.30%worse.
Ridge+MLP6821totalfittedparams meanfold.770119. Оба robustnessgate FAILED.
CV: artifacts/mixture_descriptor_v1/agent_run/cv/report.json. Независимый verifier
пересчитал метрики/контроль/gate/norm,Ridge и12CPUcheckpoints,max1.751e-6;
фиксированные Ridgebuffers не изменились. Никаких исходныхVAL/holdoutметрик.
Собран отдельный RESEARCH_ONLY refit plainMLP на всех79969TRAINстроках,
10эпохseed11/8эпохseed29=медианыCVcalibration. Это НЕ qualitypromotion и
НЕ новая независимая оценка. Single6785fittedparams,ensemble13570;36fixedzero
buffer scalars/seed не обучены. По сравнению с исходной190785сетью~28.1xменьше,
но разные рецепты не доказывают причинность представления/оптимизации.
Пакет artifacts/mixture_descriptor_v1/refit_agent_run/refit/bundle,ownApache2
hashes configs/rights/model_weights_v6.json,sourceCCBY4notice. Тензоры62298bytes.
NativeCLI minimol-mixture-descriptor predict BUNDLE --input JSON --out ARTIFACT;
default11/29logmean,--singlefixed11. Только8RDKitdescriptors/35mixturefeatures,
безMorganfingerprints. WholeSMILES/2solvents/mass-or-molefractions/TK,
binaryonly,200..500K,<=256atoms;stablephaseunverified,неpolymorphmodel.
Native32TRAINreplaymax1.773e-7;installedwheel32exact,noFP,swap/bool/single/CLI
проверены;existingvenvdeps reused,неfreshresolver. Agentpredict/bundleverifyPASS.
Новые numeric/inference helpers descriptor.py,descriptor_verify.py,
mixture_descriptor_inference.py FROZEN;новые версии для изменений.
ИсходныйVAL20027/holdout45119не использовались моделями этого этапа;
QC сборщика ранее видел все роли. HoldoutНЕмодельнооценён. Пять releasekit
профилей/старые веса сохранены. No upload/push. Нет незавершённых GPUfits.
Далее не расширять MixtureHPO автоматически: tinyresearch пакет готов,
qualitygateотрицателен. Следующий приоритет — независимая RNAкогорта:
первичныепубликации/права/задача/контекст/overlap до меток;ADMET/bind/protein/
retro/LLM/VLM остаются в очереди. Никакого actor/REINFORCE.

<!-- MIXTURE_NESTED_STABILITY_AND_COVERAGE_FOLLOWUP_04DEC -->
Latestdocs/MixtureSol_Stability_v1.md;nextqueueconfigs/research/bio_next_stage_v29.json.
Defaults sourcesv23/52unchanged,registryv39/121logical/117verified/4planned,
coveragev22/15domains/PASS0pinfailures;238typedtools,notreleasedmodels.
Original5profilekit andinferenceweights unchanged. No newqualityrelease.
MixtureTRAIN-only79969 nestedfamilyCV18fits completed:3equal-drawsamplers,
11/29fixedlogmeans. Corefit-onlynorm,disjointfamilycalibrationselectsepoch;
originalVAL20027andholdout45119NOTmodel-read/scored bythisstage.
MeanfoldMAEET.755880,curveuniform.803087,rowuniform.798581,familyuniform.788037:
ALLgatesfailed. Artifacts/mixture_cv_v1/agent_run/cv/report.json. Independent
18CPUcheckpointreplay,OOFmetrics/gatesandnormalizersverified,max1.068e-6.
Diagnostics exactsamplerreplay showed~20–78%corefitrowcoverageatcurvecheckpoints;
seen/unseenpair/composition/T/publication/basisslices alldescriptive,nocausality.
One separatelyfrozenfollowup fullpassinverse-systemsizeweightedL1,sameequal-system
objective guaranteed100%rowcoveragebeforecheckpoint. Sixfits completed,meanfold
.833860vsET.755880:gatefailed. Morestepsperepoch,NOTequalcomputecomparison.
Evidence artifacts/mixture_fullpass_v1/agent_run/fullpass/report.json and
verify_agent_run/verification/report.json;6CPUreplays+metricsgateverified.
All24newfits/diagnosticfailures preserved;do notpickbestseed,openholdoutorretune
thisrecipeagainstheldout. Sourcephaseunverified unchanged,notBigSolconfirmation.
ExactownCVtensorApache2scopeconfigs/rights/model_weights_v5.json;notinference
release. New numericmodulesresearch_mixture_{folds,cv,cv_verify,cv_diagnostics,
fullpass}.py FROZEN;newversionsforchanges. No training left running.
Nextonlysmallpredeclared35descriptorMLP/residual-branch ablationagainstmatched
ET/Ridge withnestedfamilycalibration+fixedcompute;noguaranteedgain. Keep other
RNAindependentsource/ADMETrights/bind/retro/LLM/VLMtasks moving fromqueue. No upload.

<!-- MIXTURE_MEASURED_TASK_AND_COMPACT_MODEL_04DEC -->
Latest docs/MixtureSol_Workflow_v1.md;queueconfigs/research/bio_next_stage_v28.json.
Defaults sourcesv23/52,registryv38/121logical/117verified/4planned,coveragev21/
15domains/PASS0pinfailures;232typedtools,notreleasedexperts. Existing5profilekit
unchanged. NewSolvCVandnegativeoldercontextcandidatesnowinHubregistry.
MixtureSolDBv3record18660057authorCCBY4,onlymainCSV41107737bytes verifiedMD5/SHA;
rawdata/raw/mixturesol_v1. No extratables/authorweights/code. Primarydescription
listsRecordIDbutactualCSV19columnswithoutit;ourIDsrawSHA+sourceindex.
Outcome-blindmetadataauditall175166:173716eligible,145115binary/28601pure,
4381rows/38solutesnovelbyBOTHfamily/publicationvsallBigSolraw;427novelpure.
No per-recordverifiedstablephase:NOToldSolvprimaryconfirmation. Nooldmodelscore.
Prepared artifacts/mixture_data_v1/data:145115binaryrows;TRAIN79969/462solutes/
325families,VAL20027/108/80,holdout45119/233/74. MassfractionstoMOLEusingcomponent
molarweights,sortcomponents+swapfractions;no densityguess,targetlog10reported
solutemolefraction,notg/100gorlogM. RolesbeforetargetQC,0targetQCexclusions,
allbinaryroleoutcomesreadbybuilderQC;modelsreadTRAIN/VALonly. Puboverlap11/8/8,
notstudy-independent;noimputedstablephase. Pureendpointsnottrained.
Fixed35descriptorcontrols:ETVALMAE.657202,Ridge.708128,median.846291.
NewownMixtureNet190785params/seed,381570two-seedlogmean;onefixedrecipe2fits,
11MAE.662816,29MAE.642002,ensemble.635343vsET.657202. BUTfamilymacro.671328
vs.667800andoneindividualseedworse => developmentgateFALSE;holdoutNOTscored.
NofurtherHPO/thirdseed/testopeninginthisstage. Preserveallevidence.
Bundle artifacts/mixture_neural_v1/export_agent_run/export/bundle;ownApache2
policyconfigs/rights/model_weights_v4.json,sourceCCBY4notice,negative-gatecard.
NativeCLIminimol-mixture predict BUNDLE --input JSON --out ARTIFACT;twoSMILES,
soluteSMILES,fraction1/2,fraction_type mass/mole,TKelvin. Binaryonly,200..500K,
wholeSMILES<=256;volume/pure/extra/bool inputsrejected. No fakephaseflags.
Native32caseparity+installedwheel32exact;sourcecache-reuse/verify/agentpredict
SUCCEEDED;existingvenvdeps reused,notfreshresolver. Helperssource/audit/data/
baseline/neural/inference nowFROZEN;preservepins,newversionfornumericalchanges.
NextTRAIN-onlynestedfamilyCVwithcalibrationandmatchedcontrols;onlypassedgate
permitsnewfrozenone-timeMIxtureholdoutassessment. OldSolvholdoutconsumedand
negativeunchanged. OtherRNA/ADMET/bind/retro/LLM/VLMtasksremain. No upload/push.

<!-- SOLV_CONTEXT_NESTED_CV_AND_REFIT_04DEC -->
Latestdocs/Solv_Context_CV_v1.md;nextqueueconfigs/research/bio_next_stage_v27.json.
223typedtools,notreleasedmodelcount. Existing5profilekit unchanged.
TRAIN-only3fold nestedfamily CV completed18fits,calibrationfamilieswithinfitrole
selectepochs;coreTRAIN-onlynorm andmatchedExtraTrees. No oldVAL/holdout reads.
Fixedseed11/29mean selectedpair_curve:meanfoldMAE.654954 vsET.687015(+4.67%),
pooled.646203 vs.691327;curve/familymacro improved,worstfold.65%worse.
Other2recipesfailedfixedrobustnessgate. Developmentselection,NOTindependent
superiority;initialnegativeholdoutunchanged. CVagent88.66s,allfitscomplete.
All18checkpointsCPUreplayedmax1.324e-6;OOFmetrics/gate/norm independentlyverified.
artifacts/solv_context_cv_v1/{agent_run/cv,verify_agent_run/verification}reports.
FulloriginalTRAIN57086/6392curves refitdone,epochs49/22areseedwiseCVcalibration
median;no outercheckpointselection. New2seedbundle430340parameters;single215170.
Bundle artifacts/solv_context_cv_v1/refit_agent_run/refit/bundle;ownApache2policy
configs/rights/model_weights_v3.json,sourceCCBY4notice retained;NOTqualityrelease.
No newindependentmetricsforthisrefit. NativeCPUerror1.334e-7,installedwheel
32casesexact0error,agentprediction32exact;existingvenvdeps reused,nofreshresolver.
minimol-solv-context-cv predict BUNDLE --input JSON --out ARTIFACT;defaulttwo-seed
logmean,--singlefixed11. SamewholeSMILES,stablephase,200..500Kbounds.
Newhelpers CV.py,cv_verify.py,cv_inference.py andnumericdependencies FROZEN.
NoactiveGPUtraining remains. Next prospective reviewed independent confirmation,
plus other modeldomains;do not expand HPO against consumedcohorts. No publish/push.

<!-- SOLV_CONTEXT_SCREEN_AND_ASSESSMENT_04DEC -->
Latest context result docs/Solv_Context_Models_v1.md;next queue
configs/research/bio_next_stage_v26.json. Keep releaseprogramv7 and existing
5profile researchkit unchanged. New tools4 =>219APIoperations,not219models.
BigSol task has now been MODEL-SCORED on6465holdoutrows/76solutes/56families.
Initial8neuralfits negativeVAL;one combined regularization/curve-balanced
followup3seeds passedVAL but failedholdout. Single215170parameters MAE.834480,
3seed645510 MAE.831426 vs ExtraTrees.756940;primaryCI[-.006925,.159345],no
superiority. Do not retune on this consumed holdout;preserve all11fits and
controls. Evidence artifacts/solv_context_models_v1/assessment/report.json.
Frozen protocol configs/research/solv_context_assessment_v1.json pins code,
weights/control and priorreports. Do not edit numerical helpers in place.
Separate inference bundle assessment/bundle;Apache2 ownweightdecision recorded
configs/rights/model_weights_v2.json,sourceCCBY4 notice retained;not a selected
qualityrelease. minimol-solv-context CLI takes exactlysoluteSMILES,solventSMILES,T;
whole salts retained,no fakephaseflags,stableequilibriumassumption,200..500K.
CPUVALreplaymax8.01e-7;installedwheelruntimefrom/tmp PASS usingexistingvenvdeps.
TRAIN-only3familyfolds already executed through solv.context.folds agenttool,
artifacts/solv_context_models_v1/folds_agent_run/folds/report.json. No outcome
files/outerVAL/holdout opened by this preparer;innerVAL sizes13531/30158/13397,
publicationoverlap1/3/4,notstudy-independent. Next freeze small bounded candidate
CVprotocol,foldTRAIN-onlynorm,matchedExtraTrees,row/curve/familymetrics;
no CV fits yet. Independentclaim needsnewreviewedcohort. No upload/push.

<!-- BIGSOL_CONTEXT_AND_INSTALLED_RESEARCH_KIT_04DEC -->
Latest docs/Release_Series_Execution_Plan_v7.md,docs/BigSol_Context_Workflow_v1.md,
docs/Installed_Runtime_and_Research_Kit_v1.md;source review LICENSES/BigSolDB22_Source_Review_v1.md.
Program configs/research/release_series_v7.json;queuebio_next_stage_v25.json.
Defaults sourcesv22/51,registryv37/116logical/112verified/4planned,coveragev20/
15domains/PASS0pinfailures;215typedtools. Countsarenotreleasedexperts.
BigSolDB2.2 record22648301 authorCCBY4:3files25271688bytes measuredmain125752,
methods1842,forms2295;publisherMD5/size+localSHA256 verified. No derivedgamma/
densities/code/weights. raw data/raw/bigsolv22_v1;immutable fetchrequest/receipt
wrapper research_bigsol_fetch.py reusesONLYmatchingverifiedcache. GenericHub
metadata_only remains blocked;custom bigsol.* contextcontract nowworks.
research_bigsol_source/data/baseline.py FROZENafteracceptedfit;do not mutate
their numerical/sourcepins inplace. Preparev1 rejectedBEFOREanyfit because
target-dependentduplicateflagwasininputs;snapshot/QAunderartifacts/bigsol_context_v1.
Accepted configbigsol_data_v2.json,schemaminimol_bigsol_data_v2 andloaderrejects v1.
Inputsdropvalue/rawfraction/label-derivedflag. RolesbystructureBEFORElabelQC;
zero samechemicalfamilycrossparts;protocol/formjoinsm:1,norowmultiplication.
Targetlog10reportedmolefraction,NOTAqSolDB mol/L;wholecanonicalmolecules,
no saltstripping/averaging/imputation. Equilibrium,xrd/dsc_before_after,
phase_change none,200..500K,0<x<=1,<=256atoms. Emptyform!=uniquephysicalform.
72560rows retained:TRAIN57086/613solutes/321families,VAL9009/103/76,
hold6465/76/56. Excluded319invalid,1538non-equilibscope,51335phaseunverified.
Two repeatedconditionsdifferentlabels kept;zeroexactduplicatemeasurements.
TRAIN/holdout share2publications,NOTstudyindependent. BuilderreadalllabelsforQC,
but holdoutwasNOTreadformodelfit/eval. Richoriginalprotocolsretainedraw,prepared
predictors3fieldsplusselectedmetadata/provenance,notallfusion/protocolcolumns.
OneRidge1027coeffcontrol (soluteMorgan512+solventMorgan512+T/inverseT,alpha10):
VALMAE1.590116/RMSE2.018411/rho.260669 WORSETRAINmedianMAE.939418. Negative
developmentbaseline,notnewneuralexpert orqualitywin. NoHPO/holdoutscoring.
artifacts/bigsol_context_v2/{data,baseline},aqsoldb_overlap.json. ExactAqSol
overlaps TRAIN204/613,VAL21/103,hold27/76;notdirectendpointcompatible/evidence.
New runtime.py/minimol-predict verifies frozen numericalcodepins againstINSTALLED
packagefiles,notWORKSPACE/src. All5currentSolv/GB1/BBBconfigs64VALsamplecases+
invalidmoleculesreplayEXACT withnativepredictionsinnewinstalledwheel,source
backends/tensorsunchanged. No globalnativepathpatches. FullnativeVALGPUparity
remainspreviousreports;new64samplecheckisdeploymentnotqualityassessment.
pyprojectaddsrequests dependency,entrypointsminimol-predict/minimol-context.
research_bigsol_flow explicitworkspaceperfreshprocess supports source-fetch/
verify/prepare/train/predict;TRAINcodeverification snapshots copiedfrominstalled
wheel,refusesdifferentexistingsource. No numericalcodeglobalmutation.
scripts/check_installed_workflow.py PASS finalwheel artifacts/install_check_v3/
wheel/minimol-0.1.0-py3-none-any.whl +report.json. Separatevenv,noneditablewheel,
originalcheckout/data/config/artifactsblocked,sharedexistingdependenciesfrom3
sitepackagesdirectories;NOTfreshdependencyresolver/network/OSmatrixcertification.
Actualsourceverify->prepare->Ridgetrain->predictreplayedfromcopiedverifiedraw,
holdoutfileaccessblockedfit/predict,negativeVALscorereproduced. Firstdep-path
checkfailedandwasfixed;donotclaimfreshdepsinstall. Wheelhascode/licenses,no
raw/modelpayload. GenericHubstillneedsresearchworkspace/configs;notalltools
verifiedsource-free. Keepfrozenruntimewheelidentity,notarbitrarypipversionclaim.
research_release_kit.py fixedlocalarchivebuilding/verify actualagentSUCCEEDED:
artifacts/research_kit_v1/build_agent_run/kit/minimol-research-kit-v1.tar.gz
11419537bytes,SHAef316010ddcdc6dc1d1af74deb8016cb9b6cd82cff391a745b5bf5650aed4262.
Runtimewheel+5Apacheownweightconfigs/cards/notices/examples/installproof,no
raw/TRAIN/controlpickle/optimizer. Archivecontentshash/nativeweightchecks PASS.
No publicupload/push. Apachechoicepersists;15TDCholdsremain. OldSolv/GB1archive
gains/BBBunconfirmedunchanged. NewRidgeentryisbaselineONLY. Nextscientificwork:
boundedcontextNN/strongcontrolscreen TRAIN/VALonly,thenfreeze andsingleholdout
assessment;don'tburn6465holdlabels now. Otherdomains/independentcohortsseparate.

<!-- APACHE2_OWN_WEIGHT_LICENSE_SELECTED_04DEC -->
Owner explicitly answered Apache-2.0 for ownweights. Preference persists:do not
ask again. Fulltext LICENSE-WEIGHTS copiedbyte-exact fromexistingApache2LICENSE;
scope WEIGHTS_NOTICE.md,currentattribution docs/Model_Release_Notices_v1.md,
decision docs/Model_Weight_License_Decision_v1.md. Code/data/weights termsdistinct.
Exactreviewed5configurationtensors pinned configs/rights/model_weights_v1.json:
Solvsingle/ensemble,BBB-B3DBsingle,NEWGB1ranksingle/ensemble. Owncontributionsonly,
no blanketthirdpartydata/baseweightrelicensing orclearance15TDCholds. Futureown
candidates useApachedefaultafter theirsource-specificreview. No upload/push.
Newresearch_release_license.py wrapsFROZENpreviewv2 inNEWfreshoutput,addsfull
LICENSE/NOTICE.md/SOURCE_NOTICES.md atrootandeachmodel,embeddedpolicy/tensorSHA,
machine-readablespdxfields. Nativeinferenceandtensorbytes unchanged,oldpreviews/
modelreports preserved. Historicalnotselected statements superseded bycurrent
rootNOTICE/licensepolicy. Actualrelease.license.build/verify agentSUCCEEDED:
artifacts/release_preview_apache_v1/build_agent_run/preview.
Config configs/research/release_preview_apache_v1.json. Typedtools207.
Latestprogram configs/research/release_series_v6.json;queuebio_next_stage_v24;
plan docs/Release_Series_Execution_Plan_v6.md. Defaults sourcesv21/51 unchanged,
registryv36/115logical/111verified/4planned,coveragev19/15domains/PASS0pinfailures.
Fivecurrentregistryentries exposeweight_license overlaywithoutchangingnumerics.
Scientificstatusunchanged:Solv/GB1consumedarchivegains,BBBunconfirmed. Nextactual
researchwork compatibledataadapter/freshcohort/BBBexternalQC;licensechoiceclosed.

<!-- GB1_RANK_GAIN_AND_CURRENT_CYCLE_CLOSURE_04DEC -->
Latest docs/Release_Series_Execution_Plan_v5.md,docs/Research_Closure_Status_v1.md,
docs/GB1_Rank_Recipe_v1.md,docs/Model_Release_Notices_Draft_v1.md;
program configs/research/release_series_v5.json,queue configs/research/bio_next_stage_v23.json.
Defaults sourcesv21/51metadatarecords,registryv35/115logical/111verified/4planned,
coveragev18/15domains/PASS0pinfailures;205typedtools. Countsarenotreleases.
Currentthreeexpertengineeringcycle completed,NOTallfuturemodels/publicrelease.
GB1 NEWrankrecipe:research_gb1_rank.py/gb1_rank_inference.pyfrozen;do not edit
fittednumericalcode inplace. 4recipes×seeds11/29:MLP19073 vsfactorizedpair30529,
log1p(y/.01)target,softplusz/.01expm1decode,MSEorHuber+.2pairedrank,tiegapz<.1.
FixedAdamWlr.001wd.001,clip5,batch4096,100epoch90secfitcap,earlystop20epoch/
patience15;TRAIN120249/VAL13399 blockedcontexts unchanged. 8fits37.599sGPU0.
WinneroriginalMLP architecture withnewlogHuber/rank recipe meanVALrho.742818,
vsstrongHGBabsoluteVAL.647255;factorizedrank.727995. No needbiggerarchitecture.
Confirmationseed47VALrho.742823,4.887s,100epochs. Selected recipe unchanged.
Jointrecipegain notcausalablation ofloss alone (target/decoder/batch alsochanged).
Onefrozenconsumed15712test:NEWsinglefixedseed11rho.674832 vsfrozenHGB.596030,
delta+.07880195%paired42contextbootstrapCI[+.062188,+.094669];ARCHIVED_RANK_GAIN.
NewsingleMAE.021782/RMSE.127512;newensemble57219rho.677269/MAE.019968/RMSE.116011.
HGBabsoluteMAE.040775/RMSE.224579;HGBsquaredMAE.036417/RMSE.187653/rho.461993.
Oldnegative19k/57kweights/reports preserved. No independent/SOTA/officialCV or
heldoutproteinclaim;no test-basedseedselection. NoHGBdistillation/authorweights.
Packages artifacts/gb1_rank_v1/{single,ensemble};all13399VALCPU/GPUreplay
PASS maxerror5.61e-6single/2.71e-6ensemble;isolated/tmp predictionwithworkspace
data/artifactsopenblockedPASS. Payload82408/243524bytes depsnotincluded;
CPUstatelessbatch1p50~1.35/2.86ms,3repeatdescriptive. Actualverify/predictagentPASS.
Previewv2 via newresearch_release_preview_v2.py (v1frozen/preserved),config
configs/research/release_preview_v2.json,actualbuild/verifyagentPASS:
artifacts/release_preview_v2/build_agent_run/preview contains5inferenceconfigs
Solvsingle/ensemble,BBBsingle,newGBlrank single/ensemble pluspinnedcards/notices.
Solv/GB1 archivegains,BBBunconfirmed. No raw/TRAIN/pickle/optimizer,notpublicrelease.
BBB research_bbb_calibration.py:5familyfold positivePlatt on956VALclasslabels,
crossfitBrier.101272687->.101136811(delta-.000135876),2params,fullVALslope.676795/
intercept-.134523. VALalreadyusedforselection;not independentassessment,default
deploymentunchanged. Calibratorinfer preservesauxlogBB/invalidrows,smokePASS.
BBB research_b3db_external.py:nooutcomedecode;external175 gives65structurally
eligible rows/53families vsoldBBB+consumedB3DB TRAIN/VAL/holdout;wholefamily
exact/connectivity/scaffoldunseen+Morgan<.8. Source refs overlap,classbalance
unknown;NOTindependentstudy orfrozennewscoredcohort. Labels remainunread.
research_candidate_sources.py obtainedONLYofficialZenodo metadata records
15094979(BigSolDB2.0),22648301(BigSolDB2.2),5970538(SolProp1.2),allCCBY4publisher
declarations,recordJSONSHA saved;datapayloads notdownloaded,declaredMD5notverified.
Catalogmetadata_only/REVIEW_REQUIRED. BigSolDB2.2mol/Lsolvent !=mol/Lsolution,
SolPropneutral298KsubsetrequiresREADME;noautomaticmergewithAqSolDBlabels.
Next independentwork:compatiblemeasureddataadapter withunits/conditions/phase/
source/overlap/QCbeforefit;BBB65structureeligibleclassQC protocolbeforelabels;
nextreviewedCYP/image/retrodomainsseparate. CurrentSolv1997/GB115712/BBB471tests
consumed,notfreshvalidation. Weightlicensepreference asked asynchronously,
noanswerrecorded:nochoice/uploadmade;preparednotices/localpackagesareconcrete.
No actor/push/publication;15TDCholdsremain;license ofdata/code/weights distinct.

<!-- GB1_STRONG_CONTROLS_AND_LOCAL_PREVIEW_04DEC -->
Latest docs/Release_Series_Execution_Plan_v4.md,docs/GB1_Compact_Candidates_v1.md,
docs/Release_Preview_v1.md;program configs/research/release_series_v4.json;
queue configs/research/bio_next_stage_v22.json. Defaults sourcesv20/48 unchanged,
registryv34/113logical/109verified/4planned,coveragev17/15domains/PASS0pinfailures;
194typedtools. No newneuralweights/publication,push,actor;countsarenotreleases.
GB1 existing19073single/57219fixed3seedensemble nowinference-only relocatable
packages artifacts/gb1_release_v1/{single,ensemble};gb1_inference.pyfrozen.
Strictassay SPG1_STRSG_Wu_2016,4AAorfullreference only,fullpositions265/266/267/280
onebased(paper39/40/41/54),WTVDGVexcludedfromtraining;nototherproteins/Kd/clinical.
Source-specific LICENSES/ProteinGym_GB1_Release_Review_v1.md newlypinned:
publisherXMLexplicitCCBY4supp1profiled/supp2imputedexcluded,officialAWSMIT
distributiondeclaration;HFAPIrevisionmatchesbutcardNOlicensefield. LOCAL_USE
notgrant;reviewoperationalnotblanketclearance/automaticweightlicensedecision.
Evidence artifacts/gb1_release_v1/rights_evidence_network/report.json;initial
sandboxnetworkfailure preservedseparately. No newassay/clinicalshard/authorweights.
Newfrozenresearch_gb1_checks.py:3fixedCPUcontrolfits on SAME120249TRAIN/13399VAL,
HGB4categoricalfeatures squared/absolute160iterleaf31minleaf64lr.1L2=1maxbins32
noearlystopping pluspairwiseRidgealpha10log1p/inverseexpm1clipnonnegative;
TRAINmean/median andoldrawadditive/pairwisecontrols retained. NoHPO ontest.
VALrankcontrolHGBabsoluteSpearman.647255;VALMAEcontrolHGBsquared.041533.
Consumed15712TEST:singleMAE.042269/RMSE.178770/rho.469051;
ensemble.066285/.224043/.517282;HGBabsolute.040775/.224579/.596030;
HGBsquared.036417/.187653/.461993. SingleminusVALrankcontrolrho-.126980,
1000pairedcontextbootstrapCI[-.166709,-.090581] => NEGATIVErankingresult,
not justequality. SingleMAEminusHGBabsolute+.001494CI[-.003683,.005233],noMAEwin.
Do not calloldrawRidgeMAEgain anoverallqualitywin;ensembleMAEworseTRAINmedian.
Strongassessment configs/research/gb1_strong_assessment_v1.json ->
artifacts/gb1_release_v1/assessment_agent_run/assessment/report.json.
Nativepackages full13399VALreplayPASS singlemaxerror5.73e-7/ensemble2.23e-7;
relocated/tmp predictionwithworkspace data/artifactsopenblockedPASS. Payload
81683/241071bytes dependenciesexcluded;singleCPUstatelessp50batch1~1.25ms,
32~1.36ms,256~1.93ms,3repeatsdescriptive;processRSS~595MiB includesruntime.
scripts/check_gb1_candidate.py;actualbundleverify/predictagent SUCCEEDED.
Newallowlistedresearch_release_preview.py build/verify,config
configs/research/release_preview_v1.json. Actualbuild/verifyagent SUCCEEDED:
artifacts/release_preview_v1/build_agent_run/preview contains5inferenceconfigs
for3experts Solvsingle/ensemble,BBBsingle,GB1single/ensemble pluspinnedcards/
source-notices. NoCSV/parquet/trainfeatures/labels/optimizer/controlpickle/raw,
no extras orsymlinksaccepted;nativeweightloading/hashchecks. Notpublicrelease,
model-weightlicensenotselected,runtimenotvendored,notstandalonebinary.
SolvarchivedMAEgain preserved;BBBunconfirmed/Brierworse;GB1rankbelowstrongref.
Next independentwork:GB1newTRAIN/VALdevelopmentprotocol targetlink/robust/ranking
loss+interactionaware/globalepistasis architecture,19k-100k,<=8fits,fixedbudget,
Spearmanprimary/strongHGBcontrol,thirdseed47beforeassessment. No test-basedseed
selection;15712archiveconsumed,independentclaimrequiresnewfrozencohort. Solvnew
compatiblelogScohort onlyforindependentclaim;BBBvalidationcalibration/external
eligibilitylater. Existing15TDCholdsremain;do notautomaticpublishpreview.

<!-- SOLV_FULL_CANDIDATE_CYCLE_04DEC -->
Latest docs/Release_Series_Execution_Plan_v3.md and docs/Solv_Compact_Candidates_v1.md;
program configs/research/release_series_v3.json;queue configs/research/bio_next_stage_v21.json.
Defaults sourcesv20/48 unchanged,registryv33/113logical/109verified/4planned;
coveragev16/15domains/PASS0pin failures;187typedtools. Counts are not releases.
NewSolvcycle COMPLETE:source/units/rights audit,connectivitycleanup,8fits,
seed47confirmation,onefrozenconsumedarchiveassessment,single/ensembleinference.
Code newresearch_solv_data.py/research_solv.py/research_solv_assessment.py,
solv_inference.py and scripts/check_solv_candidate.py. Fitted numerical codepins
are frozen:do not edit in place;newversion for newnumerics.
ExplicitAqSolDBauthorCC0/TDC CCBY4;rights ALLOWED_BY_REVIEWED_DECLARED_TERMS,
reviewedmetadata binding oldcanonicalreport c13092c38461c6e3bd0c015c55202c593dd94a459daa82da43ca9aba3c623415.
Targetlog10(mol/L),primarypaper DOI10.1038/s41597-019-0151-1 unitschecked.
OriginalTRAIN4897/VAL3088 had17sharednonstereoconnectivities=21TRAINrows;
newartifacts/solv_models_v1/data excludes21TRAINrows unsupervised,now4876/3088.
NewTRAIN/VAL canonical/connectivity/scaffoldgroup overlap0;bothvsarchiveTEST
connectivityoverlap0;olddata/weights unchanged. All newNN/controls same4876TRAIN.
Screenconfig configs/research/solv_screen_v1.json:countMLP271617/979137 versus
stereoDMPNN381634/1175042;seeds11/29,MAEL1standardizedtarget,AdamWlr.001wd.0001,
batch64,160epoch/90sec cap,patience15,min15epochs,min5eligibility. Actual8fits95.455s.
WinnerSMALLDMPNN381634meanVALMAE.662037 vslarge.673056;bestmatched4controls
ExtraTreescountVALMAE.781859. Fourcontrols Ridge/ET × bit/count,selectedbyVALonly.
Seed47VALMAE.662107,25.527s,45epochs;architectureselectionunchanged. GPU0only.
Frozen configs/research/solv_assessment_v1.json;full1997archivetest,alreadyconsumed.
Singlefixedseed11MAE.764329/RMSE1.078362/rho.868596 vsETcount.871198/1.186090/.835548.
PrimaryMAEdifference-.10686995%pairedfamilybootstrapCI[-.151383,-.066841],2000reps.
ARCHIVED_COHORT_PRIMARY_GAIN;notindependent/SOTA/officialtrainingclaim.
Seed29MAE.759678,seed47.751794;fixed3seedensemble1144902paramsMAE.735909,
RMSE1.056252/rho.875813 secondaryonly. NoTEST-basedseedselection.
3predeclaredTRAINmedianfallbackrows171(388atoms>256),1159/1160invalid;no row dropped,
samebound/fallbackfornewcontrols. Previous66karchivecomparisons useddifferentTRAIN
andinputpolicy,notcontrolledarchitecturecausality. Do not tune on1997consumedlabels.
Packages artifacts/solv_models_v1/export_{single,ensemble}_agent_run/bundle;
actualexport/verify/predictagent SUCCEEDED. Isolated/tmp data/artifactsopenblocked
PASS,all3088VAL CPU/GPUmaxerror1.23e-6single/5.12e-7ensemble. Payload1.535MB/4.599MB,
dependenciesexcluded;singleCPUstatelessp50 batch1/32/256~4.3/27.6/169ms;3repeats
descriptive,processRSS~708MiB includesruntime. Code isnot standalone dependencyfree.
Typedsolv.data.prepare/screen/confirm/assess/bundle.export/verify/predict. Both
solv.screen andb3db.screen permitrunnerwallbudget1800;others300,explicitGPU0.
No actor/publication/push. Existing15TDCholdsremain;reviewnotblanketlicense.
Next:GB1 exactassay rights/strongmatchedreferences/nativereportableinferenceprofile;
then scopedthreeexpertsrelease-previewmanifest. Solvnewcohort onlyforindependent
claim;B3DB stillgainunconfirmed/Brierworse,471holdoutconsumed/externalreserved.

<!-- B3DB_FULL_CANDIDATE_CYCLE_04DEC -->
Latest docs/Release_Series_Execution_Plan_v2.md and docs/B3DB_Compact_Candidates_v1.md;
program configs/research/release_series_v2.json;queue configs/research/bio_next_stage_v20.json.
Defaults sourcesv20/48 unchanged,registryv32/111logical/107verified/4planned;
coveragev15/15domains/PASS0pin failures;180typedtools. Counts are not releases.
B3DB newdedicated sharedclass/logBB preparation and numerical screen/confirmation/
assessment/inference complete. Generic sourcecatalog adapter remains metadata_only;
do not bypass endpoint contract with generic point-target training.
Newcode research_b3db_data/screen/confirmation/assessment.py,b3db_inference.py,
scripts/check_b3db_candidate.py. Numerical codepins frozen:do not edit fitted code
inplace;newrevision for numericalchanges. Data artifacts/b3db_models_v1/data,
authorCC0 sourcepins preserved,no oldheldrightsBBBweights/labels trained.
TRAINclass5250/reg621,VALclass956/reg150,holdoutclass471/reg91. Sharedfamilies
connectivity/nonemptyMurcko/CID across tasks;external-connected1137baseclass/reg
entities reserved,not1137externalmeasurements. External175 labels NOTdecoded/scored.
Chemistryholdout fresh vs oldBBB exact/connectivity/scaffold/Morgan<.8;
not study-independent,commonreferences;QCbuilder readlabels forcounts.
Screen8fits seeds11/29,MLP271682/979266,DMPNN381891/1175491;74.545totalfitsec.
WinnerlargeDMPNNmeanVALAUROC.924970 vsExtraTrees.915001/logistic.904651.
Confirmationseed47VAL.915785,24.635fitsec,selectionunchanged. AllGPU0only.
Onepredeclaredheldoutassessment completed:seed11singleAUROC.829935 vsExtraTrees
.813817/logistic.786952;primarydelta.01611795%familybootstrapCI[-.011523,.046207].
NO_CONFIRMED_PRIMARY_GAIN. Brier single.191453 worseExtraTrees.182434.
Fixed3seedensemble3526473paramsAUROC.840221,Brier.191849,secondaryonly.
AuxlogBBsingleMAE.471077/ens.443249,controlsTRAINmean only,notstrongregressionwin.
Holdout NOWCONSUMED:do not select/tune against it or claim next repeatindependent.
Singlepackage artifacts/b3db_models_v1/export_agent_run/bundle,4.71MBpayload;
export/verify/predict actualagentreceipts SUCCEEDED. Relocated/tmp prediction with
workspace data/artifacts openblocked PASS;959VAL CPU/GPUmaxerror4.77e-7.
CPUstateless APIp50 batch1~7.8ms/32~59ms/256~528ms,3repeatsdescriptive;
peakprocessRSS733MiB includesruntime,dependenciesexcludedfrompayloadbytes.
Typedb3db.data.prepare/screen/confirm/assess/bundle.export/verify/predict.
Only b3db.screen runnerwallbudget mayexceed300,max1800;directCLI training same
boundedprotocol. No actor,publication,pushorblanketrightspermission.
Next independentwork:Solv AqSolDBexplicitlicense bounded8fit/30minGPU0 development,
MAEprimary,matchedcontrols,sharedchemistrycontract/consumedstatus,thirdseed47,
inference;then narrowGB1 source-specificacceptance. BBBcalibration/newcohort later,
noarchitectureretuning on471holdout. Existing15TDCholdsremain.

<!-- RELEASE_SERIES_B3DB_SOURCE_AUDIT_04DEC -->
Latest docs/Release_Series_Execution_Plan_v1.md;program configs/research/release_series_v1.json;
queue configs/research/bio_next_stage_v19.json. Defaultsourcesv20/48,registryv31/110logical,
coveragev14/15domains;173typedtools. No newmodels/qualityclaims/publication.
Firstrelease candidatesSolv→newBBB-B3DB→narrowGB1,not all22TDC bydefault.
Solv/BBB boundedtwoarchitecturefamilies(count-FP+descriptors versus stereoMPNN),
0.3M/1M first,max1.5M,8screenfits/30minGPU0 fit-time. Thisisfuturebudget,notlaunch.
Code newresearch_b3db_source.py;sourceonly,numericalweightsunchanged.
AuthorB3DBcommit75dab1cc607bb7a03f3de5c576cffd223e767844,explicitREADMEdataCC0,
LICENSECC0-1.0;5files3090724bytes,data/raw/b3db_release_v1. GitblobSHA1/size+local
SHA256 verified. Noauthornotebooks/code/weights/extendedMordredarchivesacquired.
Config configs/data/b3db_v1.json;review LICENSES/B3DB_Release_Source_Review_v1.md.
Actualbaseclassification7807rows/7805validunique,twoinvalid5043/7737;external175,
regression1058. OldBBBalltrain_val+testunique1975;class1665exactoverlap,
6140freshexact/2058freshexact+no nonemptyoldscaffoldoverlap. External10oldBBB
overlaps/11baseclassoverlaps/68freshexact+scaffoldcontexts;reg282oldoverlap/488fresh.
Class/reg1025canonicalidentities shared;MUSTsamecompoundroleacrossheads orleakage.
Audit onlySMILES/reference/group,nolabeldecoding/splitselection/training.
confidencegroupNOTstudyorfamilyID. Source.refs available,assay/sourcehandlingpending.
External175NOTautomaticallyindependent;doNOTassume7807+175uniquemolecules.
Newb3db.source.fetch/audit/verifyagentPASS;catalogmetadata_only blocksgenericfit.
NextimplementB3DBendpoint/split/invalidcontract beforeboundeddevelopment screen;
freshcohortclaims requireactualeligibilityaudit,notnewfilename.
PolarisBiogenadme-fang-v1 explicitcuratedCCBY4candidate,butpH6.8logug/mLnot
blindlypoolwithAqSolDB;adapter/checksums/assaycompatibilitypending.
BloodMNISTCCBY4/RetroEnv-PaRoutesCCBY4nextwave;DermaMNISTNCnotunrestrictedshortlist.
GB1per-assayrelease reviewstillneeded;notgeneralProteinGymblanketlicense.
RightsgateTDC7declared/15clarificationunchanged. NoheldrightsBBBweights reused.
Receipt artifacts/execution/release_candidates_2026_12_04_v1.json.
75targetedtests/Ruff/current-index-worktree-hygienePASS. Coveragev14PASS0pinfailures,
registryunchanged110logical/106verifiedmanifests/4planned;newsource isnot newmodel.

<!-- TDC_RIGHTS_GATE_AND_LICENSED_DEV_04DEC -->
Latest LICENSES/TDC_ADMET_Endpoint_Review_v1.md and docs/TDC_Rights_and_Licensed_Development_v1.md;
queue configs/research/bio_next_stage_v18.json. Defaultsourcesv19/47,registryv31/110logical,
coveragev13/15domains;170typedtools. Numericalweights/metrics unchanged.
LOCAL_USE is internalpolicy NOTlicensegrant. MITcode DOESNOTlicense allTDCdata.
Primaryreview22endpoints:7explicitpublisherCCBY4datasetdeclarations,15mixed
unspecified/CCBY noticesrequireclarification. AqSolDB authorDataverseDOI
10.7910/DVN/OVHAW8 version1.0CC0-1.0confirmedviaAPI;TDCdeclaresCCBY4.
Other6explicit:TDCcyp2c9/2d6/3a4Veith+CarbonMangels substrate endpoints.
Sixpublisher-leveldeclaredgrants allowlocalfitswithattribution,not automatic
weightlicenseclearance. BBB/Lipo/Microsomehistoricalrightsnotfullyestablished;
newstandardfits helduntil exactsourceclarification. Noconclusionofpastinfringement.
Policy configs/rights/tdc_admet_v1.json,evidenceignoredartifacts/tdc_rights_review_v1.
Newresearch_rights.py metadataonlypreflight:knownTDCsource/reviewedevidence/
datasetbindingbeforefit. Standardrunner+Hubbaseline/neural/comparegate;
unknownTDCdenied,oldLOCAL_USElocksnotgrant. Notsecuritysandbox;historicaldirect
numericalCLI/arbitraryPythonoutsidegate. Donoteditfrozennumerics toaddchecks.
Catalogv19marks15REVIEW_REQUIRED;umbrellaCSVnowREVIEW_REQUIRED perendpointpolicy.
Registryrightsmetadataoverlay:27logicalentriesneedsourceclarification,15reviewed
trainingtermsbutreleasepending,68outsideTDCreview. Not110cleared/releasedmodels.
SixactualCYP CPUlogisticbaselinefits2060coeffeach/seed11/noHPO,artifacts/
tdc_licensed_baselines_v1. Developmentonly,oldprocessedsource/ownassemblysplit;
originalTESTNOTscored,NOT6newcanonicalcompletions. All6agentpredict2casesPASS.
Primary5AP+1AUROC(CYP3A4substrate),reportconstantcomparisonBrierCI notAPwin.
rights.audit/checkagentPASS;blockedBBB/Lipo/Microsomepreflightreceiptsretained.
CanonicalADMETcountSTILL4/22,18pending. Otherbio-source rightsnotclearedbythisaudit.
No newexperimentaldata/baseweights/publication/commit/push/actor/REINFORCE.
Receipt artifacts/execution/tdc_rights_and_development_2026_12_04_v1.json.
71targetedtests/Ruff/current-index-worktree-hygienePASS. Coveragev13PASS0pinfailures,
110logicalentries/106verifiedmanifests/4planned,NOT110licensed/releasedmodels.
NextbinaryAUROC/APcontract onpermittedCYP sources;resolve15sourcechains/exact
ChEMBLmapping orreplacewithclearsources;reviewpublicweighttermsseparately.

<!-- MICROSOME_SPEARMAN_RANK_COMPLETE_04DEC -->
Latest docs/Microsome_Spearman_Pilot_v1.md;queue configs/research/bio_next_stage_v17.json.
Defaultsourcesv18/47,registryv30/104logicalentries,coveragev12/15domains;168typedtools.
NEWFROZEN research_admet_rank.py/research_admet_rank_assessment.py/
admet_rank_inference.py;no numericaleditinplace. Frozenresearch_lipo helperspinned.
Spearman-primarycontract,TRAINmidrankpercentiletargets,tiesaveraged;MSEscore+0.1
pairwiselogisticonlogits,tiedpairsignored. NOTphysicalvalue/clinicalprobability.
MicrosomeTRAIN715/VAL166/archiveTEST221,ownscaffold-inner,notnewindependent.
66369params×3fixedseeds11/29/47,199107equalrankscoremean. Batch128,GPU0ONLY8%
memory<=120secfit,VALSpearmanmax earliesttie. Bestepochs23/27/24,completed48/52/49.
Allfitscomplete;noTESTselection/calibration/membershipchanges.
Full221testpredictionsbeforeYdecode,124clusters. EnsSpearman.5242785701 vs
Ridge.5068404727/ExtraTrees.4921030170/Tanimoto.5159371289. ALLpaired2000CIs
cross0;pointgainNOTconfirmedwin/SOTA. ConstantSpearmannull,not0;undefined
bootstrapreplicatescounted/skipped,nopseudo-zero. FallbackTRAINrankmedian
.4972027838230133,notphysicalmedian. Currenttestnowconsumed.
Four packages artifacts/microsome_rank_pilot_v1/bundle_{single,ensemble,ridge,
extra_trees}_agent_run/bundle:269657/806398/10345/2032446bytes incldescriptor,
excludesruntime. NoTRAINmolecules/rawY/reference arrays. Treecontrolnotneuralparams.
All4movedoutsideworkspace/cacheguards166VAL+1invalidexact;GPU0max1.20e-7<1e-5.
All4Hub/agentpredict+verifyPASS. Newadmet.rank.train/controls/bundle.export/
bundle.verify/assess;model.predict accepts native schemas and explicitrank_score.
LOCAL_USE,nodownload/newsource/publication/commit/push/actor/REINFORCE.
Receipt artifacts/execution/microsome_rank_pilot_2026_12_04_v1.json.
63targetedtests/Ruff/current-index-worktree-hygienePASS. Coveragev12PASS,
0pinfailures,104logicalentries/100verifiedmanifests/4planned,NOT104releasedmodels.
CanonicalADMET4/22completed,18pending,12broadworkstreams. NextreviewbinaryAUROC/
AUPRCcontracts andsource-specificrepeats;PPBR/clearance-hepatocyte stillneedreview.

<!-- SOLUBILITY_GENERIC_MAE_COMPLETE_04DEC -->
Latest docs/Solubility_Continuous_Pilot_v1.md;queue configs/research/bio_next_stage_v16.json.
Defaultsourcesv18/47,registryv29/97logicalentries,coveragev11/15domains;163typedtools.
NEW FROZEN:research_admet_continuous.py/research_admet_continuous_checks.py/
research_admet_continuous_assessment.py/admet_continuous_inference.py.
Genericdirect-targetMAEbackend pins frozenresearch_lipo helper primitives;no editinplace.
SolubilityTRAIN4897/VAL3088/archiveTEST1997,ownscaffold-inner,notofficialTDCtraining
ornewindependent.66369params×3fixedseeds11/29/47,199107equalmean.
Batch512,GPU0ONLY8%memory<=120secfit,L1TRAINnormalizeddirectY,NOTcLogPresidual.
All3fitscomplete,bestepochs16/25/26,completed41/50/51,noTESTselection/calibration.
ControlfirstfitFAILEDonlyJSONundefinedconstantSpearmanNaN,notnumericfit. Preserved
artifacts/solubility_pilot_v1/controls_agent_run;canonicalcontrols_recovered_agent_run_v2/
controls copiedsameweights/predictions,norefitting. Checks-wrapper usesnullconstant
correlation;MAE/RMSE unchanged. Agentcontrols nowuseschecks wrapper;rawhistoricalCLI
retainedbutnotpreferred. recover-controls canrepairalreadycompletenumericfits.
All1997testrows preserved inclinvalid1159/1160;ALLmodelsfallbackTRAINmedian
-2.3750473352,decidedbeforefits. PredictionsstoredbeforeYdecode.
EnsMAE1.0784313104 vsExtraTrees.8966329466/Ridge1.1989076452/Tanimoto1.3155699199.
Ens-minusExtraTreesCI[+.10947427,+.24847425],neuralworse;minusRidgeCI
[-.17612895,-.07685179],better. Notoverallwinner/SOTA,newtestnowconsumed.
Four packages artifacts/solubility_pilot_v1/bundle_{single,ensemble,ridge,extra_trees}_
agent_run/bundle;269713/806446/10414/14971764bytes incldescriptor,excludesruntime.
NoTRAINmolecules/rawlabels/referencearrays. Treecontrolnotneuralparams.
All4movedoutsideworkspace/cacheguards256VAL+2realinvalidexact;GPU0max6.15e-7<1e-5.
All4Hub/agentpredict+verifyPASS. Newadmet.continuous.train/controls/recover-controls/
bundle.export/bundle.verify/assess;model.predict accepts native schemas.
LOCAL_USE,nodownload/newsource/publication/commit/push/actor/REINFORCE.
Receipt artifacts/execution/solubility_pilot_2026_12_04_v1.json.
54targetedtests/Ruff/current-index-worktree-hygienePASS. Coveragev11PASS,
0pinfailures,97logicalentries/93verifiedmanifests/4planned,NOT97releasedmodels.
CanonicalADMET3/22completed(BBB,Lipo,Solubility);19pending,12broadworkstreams.
Nextseparatelyreviewedendpoint-specificboundedprotocol;PPBR/clearance-hepatocyte
needrepeatedmeasurementreview;primarySpearman/binarynotcoveredbynewMAEcontract.

<!-- LIPO_TRAINED_PACKAGED_04DEC -->
Latest docs/Lipophilicity_Compact_Pilot_v1.md;queue configs/research/bio_next_stage_v15.json.
Defaultsourcesv18/47,registryv28/90logicalentries,coveragev10/15domains;157typedtools.
NEW FROZEN: research_lipo.py/research_lipo_assessment.py/lipo_inference.py;
do not edit numerics in place. Protocol lipo_protocol_v1.json pins code/data before fits.
Lipo TRAIN2701/VAL659/archiveTEST840,own scaffold-inner split,not official TDC
multi-run training or new independent cohort. No new downloads/source weights.
Residual NN to calculated RDKit cLogP,2056→32→16→1,66369params×3seeds11/29/47.
All3GPU0fits complete,8%memory/120sec cap. L1 TRAIN-normalized residual objective,
selectionVALMAE earliesttie,fixed199107parameter mean,noTEST selection/calibration.
Full840testpredictions persisted before Ydecode;allrows preserved,480bootstrapclusters.
EnsMAE.5940712243 vsRidge.5868794199/ExtraTrees.6014327790/Tanimoto.8068857106.
No confirmed strongcontrolwin:ens-minusRidgeCI[-.01712734,+.03236333],
ens-minusExtraTrees[-.05385253,+.03874116]. Betterweakcontrols only,notSOTA.
Four portable single/ensemble/Ridge/ExtraTrees packages at artifacts/lipo_pilot_v1/
bundle_{single,ensemble,ridge,extra_trees}_agent_run/bundle;269623/806344/10311/
8447997bytes incldescriptor,excludesruntime. NoTRAINmolecules/labels/reference memory.
Numeric treearrays only,no pickle;ExtraTrees not counted as neuralparams.
All4movedoutsideworkspace/Pythoncacheguards660casesexact;CPU/GPU0max6.60e-7<1e-5.
All4native/Hub/agentpredict+verifyPASS. Newlipo.train/controls/bundle.export/
bundle.verify/assess;model.predict accepts native schemas. LOCAL_USE,no publication.
Receipt artifacts/execution/lipo_pilot_2026_12_04_v1.json.
45targetedtests/Ruff/current-index-worktree-hygienePASS. Coveragev10PASS,
0pinfailures,90logicalentries/86verifiedmanifests/4planned,NOT90releasedmodels.
CanonicalADMET2/22completed(BBB,Lipo);remaining20notclosedbyhistoricalweights.
Nextendpoint-specificboundedprotocol,solubilityinvalidSMILESfull-rowfallback;
review repeated measurements separately forPPBR/clearance-hepatocyte.
ConsumedBBB/Lipotestsremainfixed;newindependentclaimsneednewreviewedcohort.

<!-- BBB_TRAINED_PACKAGED_04DEC -->
Latest docs/BBB_Compact_Pilot_v1.md;queue configs/research/bio_next_stage_v14.json.
Defaultsourcesv18/47,registryv27/83logicalentries,coveragev9/15domains;152typedtools.
NEWFROZEN research_bbb.py/research_bbb_assessment.py/bbb_inference.py/
bbb_linear_inference.py;do noteditnumerics inplace. Protocol bbb_protocol_v1.json
pins source/codebeforefits. BBB TRAIN1187/VAL421/archiveTEST406,ownconservative
development,notofficialTDCtraining/notnewindependent.66,113params×3seeds11/29/47,
fixed198,339probabilitymean. GPU0only8%memory120secfitcap,allfitscomplete.
SelectionVALAUROC earliesttie,bestepochs18/19/15,noTESTselection/calibration.
ControlsfixedlogisticC1/2049coefficients,Tanimoto5TRAINrows,TRAINprior.
Full406testpredictionspersistedbeforeYdecode. EnsAUROC.8202001251 vslogistic
.8672607880/Tanimoto.8549288618. Pairedscaffoldbootstrap ensminuslogistic
CI[-.09779495,-.00160829];negative neuralquality,not superiority.
Archivedtestnowconsumed;nochangeofrecipe/membershipbasedonit.
Portable single11/ensemble/linear packages at artifacts/bbb_pilot_v1/
bundle_{single,ensemble,linear}_agent_run/bundle,267924/802319/17607bytes incldescriptor.
NoTRAINmolecules/labelsinpackages;linear isCONTROLnotnewneuralarchitecture.
Movedoutsideworkspace andnativecacheguardsPASS;single/ens422casesexactparity,
linear406exact;CPU/GPU0max1.49e-7<1e-5. Native/Hub/agentpredict3routesPASS.
Newbbb.train/controls/ensemble/assess/bundle.export/bundle.verify/linear.export.
LOCAL_USE,nodownload/newsource/publication/commit/push/actor/REINFORCE.
Receipt artifacts/execution/bbb_pilot_2026_12_04_v1.json.
37targetedtests/Ruff/current-index-worktree-hygienePASS;coveragev9PASS0pinfailures,
83logicalregistryentries/79verifiedmanifests/4planned,NOT83ownreleasedmodels.
12remainingbroadworkstreams;BBBboundedpilotcomplete,wholeprojectnotcomplete.

<!-- ADMET_CANONICAL_RECOVERY_04DEC -->
Latest docs/ADMET_Canonical_Recovery_v1.md;queue configs/research/bio_next_stage_v13.json.
New frozen module research_admet_canonical.py; do not edit numerics in place after
this preparation. Agent operations admet.canonical.prepare/verify;145typedtools.
All22endpoint raw CSVs matched pinned ZIP SHA
bd0005246cb6f1672333c28ad202112a8bf071ab65d847848715030308faf1f1.
Canonical artifacts/admet_canonical_v1/prepare_agent_run/data;all16379originaltest
rows preserved byte-for-byte,65430source development rows,1726quarantine rows.
TestY copied as opaque strings,notdecoded/usedforsplitting/training/scoring.
Not newlyblind/freshlyauthenticated upstream;oldhistoricaltests may already be viewed.
Conservative full-isomeric canonical identity, no salt/tautomer equivalence; own
seed11 scaffold-inner split,notofficialTDCtraining. Zero exactidentity/nonempty
scaffold overlap withtest. Twoinvalidsolubility testSMILES remainat1159/1160;
needpredeclared full-rowfallback,nodropping. Discordant repeatedmeasurements
NOTprovenlabelerrors:PPBR1328,clearancehepatocyte306developmentrowsquarantined;
need reviewed repeatedmeasurement protocol before broaderclaims.
BBB1187TRAIN/421VAL/16quarantine,primaryAUROC. Next freezeboundedBBBtraining/
matchedcontrols/selection before fit,thenfulltestwithoutindependenceclaim.
No newtraining/testscore/publication. LOCAL_USE/allpayloadsignored.
Source snapshot artifacts/admet_canonical_v1/source_snapshot.
Receipt artifacts/execution/admet_canonical_2026_12_04_v1.json.
12remaining researchworkstreams;firstnarrowrelease requires scopedscientificevidence,
portablepackagesandrights/cards/publicationreview,not100%projectcomplete.

<!-- RETRO_RANK_TRAINED_SEARCH_COMPLETE_03DEC -->
Latest docs/RetroRank_Trained_Pilot_v1.md;queue configs/research/bio_next_stage_v12.json.
Defaultsourcesv18/47,registryv26/76logicalentries,coveragev8/15domains;143typedtools.
NEW FROZEN modules:research_retro_tools.py/research_retro_data.py/
research_retro_train.py/research_retro_eval.py/research_retro_search.py/
research_retro_task.py. DO NOTeditnumerics inplace. Oldprototypeclasssource
models/retro_rank.py isunchanged,butactualnewweightsAREtrainednow.
RawadditionaldataONLYvisibletemplates3.642MB,SHA3c64d9caa44bed8fe02575da65d7dbf35c2046954528969f29a7def40d6f6c81.
Noalltemplates/privateevaluation/newbaseweights. RDKitexistingBSD3,notRDChiral.
Proposer4843achiral patterns/count>=5,max24templatecalls/16options/16outcomes.
NOcorpus/precedent retrieval API atall;ownroute/patent/scaffold/NN lookupabsent.
Generictemplateaggregates allowed,noinjectedwitnessoptions. Publictaskstrictly
rejectshiddenfields;onlystandardachiral single-routepilot,notfullupstreamparity.
Canonical artifacts/retro_rank_v1/data_v2,olddata/preparation_v1_snapshot retained.
512originalTRAINhashsample,familyunionpatent,parent,exactreaction,nonstockmolecule/
non-genericscaffold/Morgan2048>=.90,455components,max8tasks. Originaltask.split
ALWAYStrain,internalrolesTRAIN647states/274tasks/241families,val124/51/45,
holdout109/49/49.880coveredunique/1214uniqueconsidered,~72.5%;365uncoveredSTEP
OBSERVATIONSinclude repeats,NOTuniquestatedenominator.111unsupportedtasks,2unsupportedrefs.
1403521params single×3seeds11/29/47,fixed4210563rawlogitmean,linear2065×3.
80epochbudget/early12after20,batch32,lr.0003,GPU0ONLY8%mem<=120sfit.
All6fitscompleted. Neuralbestepoch1indicateslittledata/overfit;no superiorityclaim.
InternalholdoutensembleNLL2.294986/top1.247706 vsfreq2.684566/.174312,
stock2.207776/.403670,linear11:2.096719/.348624;linearbetterNLLCIpositive.
Allpredictionspersistedbeforeholdoutlabels;sourceTRAINbuilderQCseesallinternalroles.
Search configs/research/retro_search_v1.json:ALL150publicvalidation,128logical
calls/target,24perexpansion,32nodes,beam8,frontier16. Seed11closed36,29/47:34,
ensemble35,frequency34,stock35,linear11:35. 29unsupported remaindenominator.
NOconfirmed stock/linearwin;search isDEVELOPMENT,NOToriginalheldout/officialbenchmark/lab.
WarmproposercachewalltimesNOTfair latencycomparison;logicalcallschargecachehits.
Everyclosedroute independentlyreappliesvisibletemplates andstock/depth/cyclechecks.
Privatevalidation/test/heldoutroutes NEVERopened;originalheldouttargetsunscored.
Searchpredeclarationaddedlinear11beforesearchbasedONLYinner-valperformance;allneural
seeds/meanpreserved,nobestseedpickedbysearch. DoNOTtuneonthisscoredpublicvalidation.
NativeCPU/GPU6fits<=1e-5;109nativestatesprobmax0/choiceflips0;servingguardprohibits
private/corpus/preparedTRAINdata reads. Onlyweights+visibletemplates+stockrequired.
Newagentretro.propose/prepare/train/verify/ensemble/verify-ensemble/assess-internal/
search/solve plusHubsingle/linear/ensemble predict;oldterminalbudgetunchanged.
LOCAL_USE,allnewpayloadsignored,nopublication/commit/push/actor/REINFORCE.
Finalreceipt artifacts/execution/retro_rank_trained_2026_12_03_v1.json.


<!-- CELL_VLM_RETRO_VERIFIER_COMPLETE_03DEC -->
Latest docs/Cell_VLM_and_Retro_Verifier_v1.md;queue configs/research/bio_next_stage_v11.json.
Defaultsourcesv17/46,registryv25/69logicalentries,coveragev7/15domains;134typedtools.
NEW FROZEN modules:research_cell_vlm.py,research_cell_vlm_eval.py,
research_cell_vlm_checks.py,research_retro_verify.py,research_retro_terminal.py,
research_cell_vlm_assessment_v2.py (currentcell.assessentry,mandatoryNLLcorrection).
Old numericalmodels unchanged. core.Source only additiveimage_text/multiclass
metadata extension;metadata_only STILL blocks generic point-target training.
BloodMNIST officialZenodo10519652v3.0,35.46MB,MD57053d0359d879ad8a5505303e11de1dc,
SHA062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc.
Canonical artifacts/cell_vlm_v1/data_v2:TRAIN11943/VAL1711/TEST3421.
Removed16TRAINexactduplicates/conflicts/overlap and1VALtestoverlap;TESTunchanged,
VALmodified. Donor/slideIDsABSENT;not patientindependence. OlddatawasQCprototype,notfit.
3image_text99409params+3visioncontrol81896,ownfromscratch,noexternalweights.
Fixedmeans298227/245688. Eightfixedcell-typeprompts,CNN+charGRU retrieval,
NOTgeneral/generative/open-vocabularyVLM. Jointencodersareactuallytrained.
Testensaccuracy.942122vsCNN.936276;primaryNLL.194945vs.194383,CIsbothcross0.
NOconfirmedCNN/SOTAwin. Canonical assessment_v2/report.json preservesoldassessment
withNLLcomparisonclippingbug(epsilon1e-12vsdtypeepsilon);newchecks derivative
fixesmetricsONLY,re-readalreadyopenedlabels,nochangedweights/selection.
CPU/GPUvalidationmax5.85e-6<1e-5;64nativecasesmax7.95e-8,choiceflips0.
Source LICENSES/BloodMNIST_Local_Review.md,LOCAL_USE,allpayloadsignored.
Retro data/raw/retroenv_runtime_v2:fullcorpus343665/visible177822,stock102915,
ONLYprivateTRAIN29.08MB. Privatevalidation/test/heldoutNOTacquired.
SourceFineEnvsfee6f71a70d0df315c2e2712859eb15689968b3a reviewedastextApache2,
NOupstreamcodeexecution/vendoring. Ownachiralexactcorpusverifier,NOTfullupstreamparity.
artifacts/retro_corpus_v1/acceptance/report.json:32/32knownTRAINwitnessvalid,
8unsupportedstereocasesexcluded,closuremutationcontrolsPASS. NOTsearchquality.
retro.corpus.verify usesTRAINonlyterminalledger,oneverdict/target/source,
idempotentsameinput;noalternativehidden-libraryprobes inthisresearchtool.
ThisisNOTfilesystemsecuritysandbox. Nativepublictaskrejectshiddenfields.
RetroRankstillUNTRAINED/training_ready=false untilvisibletemplateadapter,
TRAINownkeys/scaffold/near-duplicatehiding,positive-onlylabel/searchprotocol.
Alljobscompletedbeforefinalreceipt;GPU0only8%memory<=120s/fit,noactor/reinforce,
nopublication/commit/push. Newreceipt artifacts/execution/cell_vlm_retro_2026_12_03_v1.json.


<!-- ASSAY_RANK_AND_LLM_PILOT_COMPLETE_03DEC -->
Latest docs/AssayRank_and_LoRA_Pilot_v1.md;queue configs/research/bio_next_stage_v10.json.
Defaultsourcesv16/44,registryv24/61logicalentries,coveragev6/15domains,124typedtools.
NEW FROZEN modules:research_assay_rank.py/research_assay_rank_eval.py/
research_rank_linear.py/research_llm_pilot.py/research_llm_binary.py.
Old research_sft.py/data/specs and allpreviousnumericalruntimesUNCHANGED.
Rank artifacts/assay_rank_v1:144129single×3seeds11/29/47,432387fixedmean;
linear3075params;sourceexistingNIHTox21originalTRAINzip,NOTnewofficialtest.
3fullymeasuredassaysSR-ARE/SR-MMP/SR-p53,40fixedqueries,16maxoptions,
train1763/112pools/4480queries,val309/20/800,test338/23/920;scaffoldsnotshared.
Testensregret.22010870vsprior.23641305/linear.19746378;CIsbothcross0,
NOstrongneuralqualityclaim. LogicalhardMWmask;allineligibleabstain=-1.
NativeCPU/GPUtol1e-5;920nativechoice/linear0disagreements,maxscore6.36e-7.
LoRA artifacts/research_sft_pilot_v2:localQwenbase060db6499f32faf8b98477b0a26969ef7d8b9987;
494032768base+540672LoRA=494573440TOTAL,NOT540kmodel.
160steps,batch2,320presentations/192uniqueof256TRAIN;128development.
Native reload0,TRAINprobeNLL2.07170→.90856notbiologicalevidence.
LegacyANDnative-turnfreegeneration0/128valid,NEGATIVEpreserved.
Qwentemplateends151645whilebaseEOS151643,newwrapperstopsbothbutmodelstill
continuesifitdoesn'temitnativeend;doNOTclaimformatfixed/repairJSON.
SEPARATEbinaryfullresponse-likelihooddiagnostic:baseAUROC.451999/Brier.249877,
adapterAUROC.639929/Brier.236431,priorAUROC.5/Brier.244629.
PointgainDEVELOPMENTonly,notcalibratedbiologicalprobability/newindependenttest.
Nonewweightsdownloaded,nobaserewrites,GPU0only,Rank8%mem<=120s/fit,
LoRA35%mem<=180sfit/boundedgeneration;nojobsleftwhenreceiptcomplete.
Allpayloads/weightsignored;LOCAL_USE,noupload/commit/push.
StillneedsRetroRankreviewedverifier,VLMrevieweddata/backend,broaderRank/LLM,
freshRNA/protein/CDStransfer,ADMETcanonicalaudit,Edit/lenticonfirmation.


<!-- DAVIS_BIND_PRECISION_COMPLETE_03DEC -->
Latest docs/Bind_and_Precision_Davis_v1.md;queue configs/research/bio_next_stage_v9.json.
Catalogv16/44,registryv23/55logicalentries,coveragev5/15domains;111typedagenttools.
NEW FROZEN numericalmodules:research_davis_data.py,research_davis_models.py,
research_davis_ensemble.py. NEVEReditinplacetofix/tuneoldruns.
Canonical artifacts/davis_pilot_v1/{data,bind,precision};native_parity.json.
Bind3seeds11/29/47,480769params each,1442307fixedmean;Precision269728/809184.
Both originalvalidationgatesPASS;test predictionspersistedbeforelabelsdecode;
sourceingestionQCdidseelabels. Binddoublecoldscaffold/5mercomponent,NOTofficialDavisfolds
orverifiedkinase-familyidentitysplit. Precision19canonicalpointmutants/sixgenes;
providedmutantseqwasWT,reconstructedexactlyfromreviewedUniProt+annotation,
notassayconstructsequencing. CappedKd10000→pKd<=5,bothcappedΔUNKNOWN,nofakezero.
BindtestexactMAEens1.02428560;constant.93091947,ligandonly.95191688,bothbetter;
negativequality,notmultitargetsuperiority. PrecisiontestMAE.50335151vszero.62874776;
19.94%lower,bootstrapCI[-.17336,-.08688];vsmutationmean.54155391CIcrosses0.
Allseedspreserved,nochoosingbestseedontest. Nativeparitytol1e-5,originalstrictswap
assertfailed~1.94e-8floatingpoint,documented;identity0,nochangedweights.
RightsLICENSES/Davis_Bind_Precision_Review.md:LOCAL_USE,noupload/redistributionapproval.
GPU0only,8%memory,<=120s/fit,8fitscompleted;nojobsremainfromthispilot.
RemainingRank/RetroRank/LLM/VLM/broadertransfer/ADMETrepairnotcomplete;usev9queue.


<!-- REAL_PROTEIN_AND_CDS_MODELS_COMPLETE_03DEC -->
Latest docs/Protein_and_CDS_Models_v1.md;current queue configs/research/bio_next_stage_v8.json.
Catalogv15/43,registryv22/47logical entries,coveragev4/15domains:NOT47ownreleasedmodels.
SixnewGPU0fits fromscratch,seeds11/29/47,NOteacher. New FROZEN numericruntimes:
research_gb1.py/research_gb1_ensemble.py/research_cds_data.py/
research_cds_reference.py/research_cds_ensemble.py. DO NOTeditnumerics inplace.
GB1 officialHFsha1ea2aa10a328cc085b64328e790c54755fe32b10;149360mutants(noWT),
4sitesmappedexactly265/266/267/280full448AA. Counts120249/13399/15712,
disjoint40/41paircontexts322/36/42groups;ONEprotein,NOprotein-family/officialCVclaim.
19073params single,57219fixed3mean;protocolconfigs/research/protein_gb1_protocol_v1.json.
TestensembleMAE.066284638/rho.517281786 vsadditive.143253085/.476564951 and
pairwise.112923810/.327930617. Mean3singleMAE.072973310/rho.479487591.
Seed11MAE.042268561butsingle11rho.469050586<additive;NOallmetrics/single uniformwin.
Canonical artifacts/protein_gb1_v1/{data,controls,seed11,seed29,seed47,ensemble_final,assessment}.
Prototypewrapperoldensemble archived withsnapshot;finalwrapper removedunusedimport,
NOT changedmixture/selectedweights. RightsLICENSES/ProteinGym_GB1_Review.md,LOCAL_USE.
CDSrealRefSeqGCF_000009045.1/NC_000964.3 andGCF_000011645.1/NC_006270.3.
FASTA/GFF3.42MB,publisherMD5+localSHAverified. Referenceannotations,NOTwetlabtruth.
Canonicaldata artifacts/cds_reference_v1/data_v2:1024bp,edge129,validcenter766;
train3082/val1025,region/genequarantine[3156664,3165990);second-species516windows,
395256validbases/strand. Not whole-genome/gene-family benchmark. Prototypeedge128NOTfit.
39298params/seed,117894fixedmean,30epochs/batch64,~12secfit/seed,GPU0only,8%memcap.
TransferensembleF1.944095846/MCC.899910406 vs7mer.472573100/.183582801;
single11.947727961/.906876589,single29.930961972/.876142848,single47.929540451/.873892997.
All retained,NOtestseed/thresholdselection;threshold.5fixed. No Carbon-A/Prodigal/SOTA/fullgenefinderclaim.
Canonical artifacts/cds_reference_v1/{data_v2,control,seed11,seed29,seed47,ensemble,assessment}.
Both studies locks+ALLcandidate/controlpredictions written beforeassessmenttargets;
sourceingestionQCseeslabels/annotations,not freshblind unknownbiology. Serving reads no labels.
CPU/GPUvalidationnativepass<=1e-5;fullensembletestpredictionreplaynofitting/targetreadpass.
Agentprotein.gb1.* andcds.reference.* tools added;bothnative/Hubmodel.predict supported.
Sourcecardsmetadata_only mean specializedbuilderrequired,not absentdata. Generalprotein,
Bind/Precision/RetroRank/generalRank/usefulbioLLM/VLM/broadertransfer/releaseNOTcompleted.
No publication/push/newdataweightsinGit. Finalreceipt artifacts/portfolio_training_v1/status_final.json.
237profiletests/Ruff/current-index-worktree-hygienePASS. Agent104typedops;
8newinference routes/32inputs matchnative exactly. Allcurrent47registryentries include
43verifiednonempty manifests and4planned;coverageauditPASS,nocurrentpinmismatches.

<!-- RNA_BUNDLES_RECOVERY_SESSIONS_COMPLETE_03DEC -->
Latest docs/Research_Completion_v1.md;current queue configs/research/bio_next_stage_v7.json.
Default registryv20/39 logical entries,coveragev2/15 domains;NOT39ownreleasedmodels.
RNA inference-only packages artifacts/rna_inference_v1/{single,ensemble}:62753/188259params,
264430/777150bytes,304syntheticparity maxerror0;isolated outside-repo Python32records error0.
No training-folder dependency at serving;LOCAL_USE,noupload. Frozen rna_inference.py and
research_rna_bundle.py underlie these packages:do not edit numerics inplace after this receipt.
Recovered own Editmap909792,Editpaired904544,lenti893918 weights withoutoptimizer:
artifacts/model_recovery_v2;3registry entries,predict route supported.
New frozen runtimes research_model_recovery.py/research_legacy_replay.py. Original GPU0
cuDNN-TF32=true,linear-TF32=false replay4302/4302/13107 records:maxerror3.33e-10/9.05e-9/0.
StrictCPU failures preserved in model_recovery_v1:paired.000113/lenti.000965;do not loosen
tolerance or rewrite negatives. Replay reads inputs+IDs,NOTdelta/activity/y;no new quality metrics.
Tox21 native panel+fixedensemble checked4structures/12heads,error0,no newfit/test.
Research_sessions.py implements typedDAG,budget,attempts,flock,asyncstart,inspect/resume/cancel,
input/code/receipt identities;workercrash aftersuccess recoversreceipt insteadof refitting.
Real lipophilicity verify/profile/baseline/predict4jobs andRNAexport/verify/benchmark3jobs pass;
resume added0attempts. artifacts/research_sessions_v1/acceptance.json. No actor/REINFORCE.
ProteinGym metadata review only LICENSES/ProteinGym_Metadata_Review.md:HFsha
1ea2aa10a328cc085b64328e790c54755fe32b10;no payload or training approval. HFtrain isstorage,
not oursupervisedsplit. New families andfreshRNAheldout remain explicit v7requirements.
Old numeric sources/cards retained;newweights/rawdata ignored;no publication/commit/push.
223profiletests/Ruff/current-index-worktree-hygienePASS. Agentmodel.predict5routes/56inputs
matchnativeAPI exactly. Finalreceipt artifacts/research_completion_v1/status.json.

<!-- MODEL_PORTFOLIO_RECONCILED_03DEC -->
Current coverage: docs/Model_Portfolio_Status_v1.md and
configs/hub/model_coverage_v1.json. Current followup queue:
configs/research/bio_next_stage_v6.json (supersedes v5).
Run `python -m minimol.hub model-coverage --out artifacts/model_coverage_v1/report.json`.
36 registry entries include 4 planned placeholders, references, baselines and wrappers;
do not describe them as 36 own finished models. 32 nonempty manifests and their
linked evidence are hash-pinned; this audit does NOT load weights or evaluate labels.
Own trained domains: Reg, RNA/MRL, selected molecule endpoints and Tox21.
Historical ADMET22, Edit neural and lentiMPRA pilots exist outside current registry:
recover/replay before duplicating or claiming missing. ADMET split/metric issues remain.
Tox21 panel/3-seed ensemble/calibration ALREADY EXIST: v5 new-panel task was stale.
CDS F1~.989 is synthetic smoke on8validationwindows, not biological evidence.
Bind multitarget, Precision, Protein, RetroRank, general candidate Rank and useful
bio LLM/VLM models are not completed. No new training/publication in this audit stage.
Next: inference-only RNA package/fresh reviewed heldout; existing Tox21 reuse;
typed research sessions; historical recovery and measured new-family preflight.

<!-- RNA_PRETRAINED_MAE_WIN_COMPLETE_03DEC -->
Latest docs/RNA_Pretrained_Win_v1.md;receiptartifacts/rna_pretrained_v1/status.json.
NewFROZENruntimes research_rna_convergence/grouped/quality/pretrained/transfer_recipe/
compact_ensemble/transfer_evaluation/transfer_lengths.py;DO NOTeditnumerics inplace.
18newtrajectories9parentcurrentAdamRNGcontinuations30→90+3coldmaskedGN90+6pretrainedFT90.
Negativecontrolsmeanvalidation:fixed.485371884/projected.409662419/GN.419981430,
reference.396461732;allpreservedartifacts/rna_convergence_v1 andrna_grouped_v1.
Winningrecipe ownsourceGSM3130435 oldGated37k/reference474681 models239887TRAINsameDataSHA
040d3d3c1e2bd3db525b17029dafaff3641dd8964d2e204223283bc3a42af60f,seeds11/29/47,30epochs.
Sourceheadextendedto100positionsleft50newcolumns0,maskedGNvalidpositions inGated;
62753params vsreference714681. Standardizedsource50ntfunctionpreserved(float tol),
raworiginalMRLnotpreservedaftertargetTRAINscaler. Target45027train5558val,90epochs,
Adam.0001constant,batch1024,bothfamiliesidenticalrecipe/source data. No teacherlabels.
Protocolconfigs/research/rna_pretrained_protocol_v1.json sealedbeforefits;seed11gatepoint
MAE.316882<.318957passed(butCIcrossed0),then29/47;all6resultsretained. Confirmation
collectionconfigs/research/rna_transfer_confirmation_collection_v1.json. DevmeanMAE
.316441064vs.324950868,delta-.008509804CI[-.013167569,-.003896045],conditionalgate/selection.
SeparateassessmentlockedALL6members+2fixedensembles BEFOREtargets;priorbenchmarkwasalreadyviewed.
Randomtest5586meanofsingleMAEs .316335392 vs .327336979 (3.3609%lower),all3pairswinMAE,
CI delta[-.015503682,-.006518710];human3431/2757groups .291954547vs.303798953(3.8988%lower),
CI[-.017187087,-.006662034]. Candidate11.39xfewerparams. No targetfit/calibration/seedpicking.
Fixedequalmean3ownmembers188259params,not singlemodel;referenceensemble2144043params.
Randomtestensemble.300502020vsrefensemble.309818650(3.0071%lower,CI[-.014271078,-.004267358]);
human.278479398vs.287613674(3.1759%lower). Againstfixedreference11single test.326610133,
ownensemble7.9937%lower and3.80xfewerparams. RefensembletestSpearman.91547757>
own.91397405:DO NOTclaimallmetricswin. Same-study/inferredchemistry/suffixnotgenes,
sparse85–100117test49human;76lengthsupplementexplicitmissing/singletonnulls.
Assessmentnotfreshblind/SOTA/Malinois/LLM/externalpublishedweights orindependentlabclaim.
No furthermodel/weightsselectionafterassessment. Ensemblessecondaryplansealedbefore29/47fit;
3trajectoriesvs1not same-training-budget. Parent/sourceweightsowntrained,no externalpayload.
Native12cold+6transfermodels,2ensembles,9017rowbenchmarkreplay+bootstrap,lengthsupplementverified.
208profiletestsPASS,Ruff/hygienePASS;32rowagentinference single+ensemblePASS. Runtime
standaloneensembledoesNOTloadsourceinitializationweights;inference-onlybundleyetneeded
becausecurrentruntimeschecktrainingrunfiles.DO NOTpublishrunfolders/validationlabels.
Agent84ops;catalogv13/40,registryv19/36adds63kdefault11/188kensemble+matchedreferences;oldweights/cardskept.
Canonicalartifacts/rna_pretrained_v1/{runs.json,summary_agent_run/summary,
build_gated63k_ensemble_agent_run/ensemble,build_reference_ensemble_agent_run/ensemble,
freeze_assessment_agent_run/lock,assessment_agent_run/evaluation,verify_assessment_agent_run,
length_supplement,benchmark_card.json,status.json}. Rawdata/weightsignored;LOCAL_USE,
reviewLICENSES/Sample2019_Pretrained_RNA_Review.md,nopublication/commit/push/historyrewrite.
Nextconfigs/research/bio_next_stage_v5.json:freezewinningweights,inference-onlybundle
withoutoptimizers/checkpoints/validationlabels,reviewfreshindependentheldoutsource,
source/weightredistributionreviewbeforeanyupload. Tox21compactpanel/researchsessionsretained;
noactor/RL. Historicalstagesbelowarenotcurrentqueue. Old:memory:.sesstageddeletionpreserved.

<!-- RNA_READOUT_DEVELOPMENT_COMPLETE_03DEC -->
Latest docs/RNA_Readout_Development_v1.md;receiptartifacts/rna_readout_v1/status.json.
NEW FROZENresearch_rna_readout.py (versionedcopytrainloop+frozenbaselinecore/helpers);
DO NOTeditnumerics inplace. Priorfrozenmasked/data/eval/50ntunchanged.31681params,
+1600shared16x100positionprojectionreplaceshardprox16,head/core/mask/recipeunchanged.
CPUsharedweights/RNG/initialfunctionexact,CPUcontrolhistory/bestweights==frozenloop,
CPUprojectedresume7+23==30exact;GPU0syntheticinitialoutputsmaxdiff0forall3seeds.
Protocolconfigs/research/rna_readout_protocol_v1.json,collectionv1,sealedbeforefit.
3freshseed11/29/47GPU0fits30epochs,batch1024,Adam/MSE/TRAINscaler/samecosine;6oldcontrols/
refsreused.Nopretrainedinit,controlweightsloadedonlyforchecks. Totaltrainprocess≈36s;
bestepochs30/30/28. ValidationprojectedMAE.42283828/.41287941/.41406569,mean.41659446,
controlmean.48802180,14.64%lower.All3pairs lowerMAE/RMSE,higherSpearman;all4ranges lowerMAE.
Reference714681mean.39646173;ourMAE5.08%higher,ours22.56xfewerparams. GOdevelopmentcriterion
passed(delta-.0714273358,conditionalCI[-.0796424172,-.0629404305],5558suffixgroups).
NOTindependenttest/SOTA/geneheldout;priorrandom/humanbenchmarkalreadyviewed.
Test/humanlabeltablesNOTparsed/scoredthisstage;donotassignoldtestscores tonewweights.
Native3validationreplays+summary/bootstrapverified,maxGPUCPU3.37e-6tol1e-5;agentinference32PASS.
192profiletestsPASS(6new),Ruff/hygienePASS.Agent67opsreadouttrain/verify/summarize/verify-summary;
onlytrainGPU0opt-in,others/defaultCPU,GPU1unused. Registryv18/32addsprojectedseed11card/evidence;
default11notbestseed29,nooldweights/cardschanged,noensemble.Catalogv12/40notesonly,genericguardkept.
Canonicalartifacts/rna_readout_v1/{initial_gpu_parity.json,training_freeze.json,
projected16_11_agent_run/model,projected16_29_agent_run/model,projected16_47_agent_run/model,
summarize_agent_run/summary,verify_summary_agent_run,status.json}. LOCAL_USE,no publication.
Projectionlearnsnonzero distalweights,butalsochangesproximalmixing;notcausalDNAimportanceclaim.
Next configs/research/bio_next_stage_v4.json:oneconvergencecontinuation30→90lr.00005,
ALLfamiliesfixed/projected/reference×3seeds,parentcurrentmodel+Adam+RNG+parentbestpreserved.
NewversionedbackendandCPUresumetests,strictparentSHA/spec/data;donotmutateoldcheckpoints/specs.
Developmentonly,nosweep;freshreviewedheldoutneededforconfirmatorywin. Long85–100sparse,
validation97/98absent. Tox21panel/researchsessionsretained;noactor/RL.
Gitprotectionsunchanged,:memory:.sesoldstageddeletionpreserved,nocommit/push/historyrewrite.
Historicalstagesbelowarenotcurrentqueue.

<!-- RNA_MASKED_MODELS_COMPLETE_03DEC -->
Latest docs/RNA_Masked_Models_v1.md;receiptartifacts/rna_masked_v1/status.json.
NewFROZENresearch_rna_masked.py and research_rna_masked_eval.py;DO NOT editnumericsinplace.
MaskedGated30081params(width32,d2/4,positionLN,mean/max+prox16+length,head32);
maskedindependentOptimusstyle714681(3conv120k8,flatten100head40). FullACGT25–100+validmask,
invalidpaddingvaluesinclNaN ignored,invalidgrad0;contiguoussuffixmask25..100 enforced.
Protocolconfigs/research/rna_masked_protocol_v1.json SHAsealedbeforefit;collectionv1.
6freshGPU0fits seeds11/29/47,30epochs,TRAINscaler,MSE,Adam.001,3flat+cosine.00005.
Syntheticthroughput512vs1024selectedmatched1024beforestudylabels;8%allocator,TF32off,GPU1unused.
Allrunscompletewithoutresume;CPU7+23resume==30bitexact tested. Sixprocesses≈180s,trainloops162.5s.
Randomtest5586/5586groups meanMAE.5024008924 vs.3998544402;compact25.65%worse,delta+.1025464522,
conditionalCI[.0929014342,.1129810195]. Human3431/2757suffixgroups .3853753007/.3467152295,
11.15%worse;CI[.0292119156,.0486230358]. All3pairs/all4ranges worse;GOcriterionFAILED.
Compact23.76xsmaller,notqualitywin/SOTA/Malinois/LLM/originalOptimusclaim. Noensemble/bestseedpromotion;
default11kept,old37k50ntmodel+evidenceunchanged. Noheldout/humanfit/calibration.
FreezeALL6beforelabels;allpredictionsbothcohortsbeforetargettableparse;nativeCPUreplay9017*6
andaggregates/bootstrap/criterionverified. Native6validation5558eachGPUCPUmax2.81e-6tol1e-5;
agentmodel.predict32inputsPASS.186profiletestsPASS(incl15hygiene),Ruff/hygienePASS.
Agent63ops addsrna.masked.train/verify/freeze/evaluate/verify-evaluation;onlytrainGPU0optin,
others/defaultCPU. Catalogv11/40taskadapterlocaltrainingnotes,metadata_onlygenericblocked;
registryv17/31addscompacttradeoff+localreferencecardsseed11. All6variantsretainedlocal.
ReviewLICENSES/Sample2019_Variable_Training_Review.md;LOCAL_USE,nodata/modelrelease. Same-study,
chemistryinferredmethods,derivedsuffixnotgenes,long85-100tail117random/49human,sparsecounts/metricsnull.
Canonicalcacheartifacts/rna_masked_v1/{freeze_agent_run/lock,evaluate_agent_run/evaluation,
verify_evaluation_agent_run,six_native_checks.json,series_card.json,status.json};allweightsignored.
Nextconfigs/research/bio_next_stage_v3.json:CONTROLLEDdevelopment hardprox16→trainable100to16
positionprojection+1600params(est31681),samecore/head,exactinitialfunctioncheck+distalgradients.
Currentgapcausenotproved(width/norm/capacity/updatesconfounded). Do NOTretunescoredbatchtest/human
andclaimfreshblindwin;freshreviewedcohortneededforconfirmatoryclaim. Tox21panel/researchsessionsnext,
noactors/RL. Historicalstagesbelowarenotcurrentqueue. Repositoryhygieneprotectionskept;
:memory:.sesoldhistoricalartifactknown,stageddeletionpreserved,nocommit/push/historyrewrite.

<!-- RNA_VARIABLE_DATA_COMPLETE_02DEC -->
Latest docs/RNA_Variable_Length_Data_v1.md;receipt artifacts/rna_variable_v1/status.json.
NEW FROZEN research_rna_variable.py schemasv1,do noteditnumerics inplace. Priorfrozenmodules
untouched. Protocolconfigs/research/rna_variable_protocol_v1.json pinspayload/metadata/notebook.
GSM4084997 raw106530rows15,437,518bytes SHA067dafb970278953cad66c5e5caa0cd97e235cef04f5aff36b2d32bfffa1e36c.
Actual25–100ntACGT,lenmatches;readdepthtotal_reads=sumraw0..12,NOTnormalizedtotal.
Explicitset=random/human/controls/with_uaugs/no_uaugs;NOgene/transcript IDs.
Prior449541unique435/436/443UTRs+443mothers,sourceLABELSNOTread. CDSalignedsuffix25
exact/H1connectedcomponentsallrawbeforeQC;transitivecomponentexclusion andcrosscohort
quarantine;12621sourcefamilyrows(11604human+1017controls)removed;QC>=100reads+finiteMRL.
Random45027train/5558validation/5586test;3431humaninputs,separateheldouttargetfiles.
61,099retainedincl1497quarantinecontrol;no targetscoring/training/modelorqualityclaim.
Encoderfull-lengthrightaligned4x100float32+1x100mask,NOcrop/Nbases/RC;old50ntmodelunchanged.
Groupingisderivedsuffixfamily,NOTgeneheldout/homology/indelfirewall. Long85–100nt sparse:
963train110val117test49human;val97/98,test98,human97/100absent. Countcoverage required.
Nativeprepare/verifyviaagentPASS;verifydoesnotparseheldout/humanlabels.163testsPASS(11new),
RuffPASS.58toolsaddsRNAvariableprepare/verifyCPUonly;nativefetchboundeddata/rawCLI.
Catalogv10/40LOCAL_USEadaptermetadata_only generictraining/fetchblocked;registryv16/29
unchanged/defaultweightsretained. ReviewLICENSES/Sample2019_Variable_Length_Review.md;
chemistryinferredmethodsnotexplicitsampletag,same-study/notindependentlab;GPLnotebookJSON
readonlyneverimported/executed;data/artifactsignored,no redistribution/modelrelease.
Nextconfigs/research/bio_next_stage_v2.json:implementmaskedGated~30k/maskedOptimusstyle100nt,
instantiateparamcounts,CPU mask/loss/reload/resumetests,measureGPU0batch512/1024beforefit,
lockmatchedrecipe/seeds11/29/47/MSE/Adam30epochs and<=120sresumechunks. DO NOTscoretest/human
beforeallmodelslocked,fitcalibrationonhuman,orpromisewin. Iftrainlow-readaugmentationneeded,
newtaskversionBEFOREmodeloutputswithheldoutsunchanged. Tox21panel/researchsessionsnext;noactors/RL.
Below arehistoricalstages,notcurrentqueue.

<!-- RNA_DESIGNED_TRANSFER_COMPLETE_02DEC -->
Latest docs/RNA_Designed_Transfer_v1.md;receipt artifacts/rna_designed_v1/status.json.
NEW FROZEN runtime research_rna_designed.py finalschemasv2,do noteditnumerics inplace.
Protocol configs/research/rna_designed_protocol_v2.json;v1historicalsuperseded,notexecutable.
All6modelslockedbeforeacquisition;no newtraining,CPUonly,no fit/calibration/ensemble.
100017rawdesignedrows,payloadSHA b72ac298cb0f4d21f911d330c0def06f8d94f15d9f8cc22f3a50ae87a7ef7ee5.
Actual50nt;total=sumraw0..13,rl=MRL;gene/transcript/library/designed/mother annotations.
354377unionpriorrawinputslabelsNOTread;excludeexact/H1target/mother+mappedtargetfamilies.
Final35255rows/10cohorts,human19643/12420ENSG;meanMAE1.030180vs1.073561(4.04%lower).
All3pairslowerMAE/RMSE,higherSpearman;humanconditionalgeneCI[-.04654064,-.04036254].
Absolute predictionbiasabout+1MRL,corrR2~.77butdeterminationR2~.2;no targetcorrectionfit.
1of7engineeredcohorts worse;SNV856refs/2044variants848reffamilies,nopaired-effectclaim.
InitialSNVgroupbugIDinsteadmotherfixed,28variants+11refsadditionallyexcluded;
primaryinputs/targetsidentical,maxpredparity1.87e-7;initialreceiptsSUPERSEDED,
sourcecachedignored;correctedpassNOTsecondblindtest. Canonical correctedruns only:
artifacts/rna_designed_v1/{prepare_corrected_agent_run/data,evaluate_corrected_agent_run/evaluation,verify_corrected_agent_run}.
Nativeall6*35255CPUreplay+metrics/bootstrapverified.152testsPASS(10new),RuffPASS.
Agent56ops addsrna.designed.prepare/evaluate/verify CPUonly;catalogv9/39source
LOCAL_USE explicitreviewedeval adaptermetadata_only generictraining/fetchstillblocked;
registryv16/29addsverifiedtransfercardhash,oldmanifest/default11/weightsunchanged.
Review LICENSES/Sample2019_Designed_Evaluation_Review.md. Same study,notindependentlab,
not publishedOptimus/Malinois/LLM/SOTA comparison;chemistry inferredmethodsnotexplicitsampletag.
Payload/GPLreadonlynotebook/weightsremainignored,no gitindexentriesorpublication.
Next configs/research/bio_next_stage_v1.json:RNA25-100GSM4084997metadata+rights+schema
reviewandcontext/length/familycontract BEFORE fitting;Tox21compactmaskedpaneldata
preflight;researchsessionsreceipt-linkedjobstates/resume. No targetretuningoractors/RL.
Below arehistoricalstages,notcurrentmetadatareadiness.

<!-- RNA_GATED_SEED_CONFIRMATION_COMPLETE_02DEC -->
Latest docs/RNA_Gated_Confirmation_v1.md;receipt artifacts/rna_confirmation_v1/status.json.
New FROZEN research_rna_confirmation.py independentversionedcopy offrozenupdate loop,
using frozen network/encode/schedule/metrics. DO NOT editnumericalruntime inplace.
CPU seed11 exactlymatchesfrozenbaseline history/bestweights;seed29resume7+23==30exact.
Protocol configs/research/rna_confirmation_protocol_v1.json hashlockedbeforetraining;
collection configs/research/rna_confirmation_collection_v1.json. Seed11reused2models;
4freshtrajectories29/47 completed30epochs,6newtrainprocesses incl2reference resumes23→30.
Same239887fit/20kvalidation,113fitneighborsremoved earlier;no oldtestlabels/scores.
Gated37k MAE11/29/47 .291837193/.291393445/.295736426;mean .2929890213,std .0023896445.
Reference474681 .338758802/.319947379/.341595765;mean .3334339818,std .0117655617.
MeanMAE12.1298%lower at12.78xfewerparams;all3pairs lowerMAE/RMSE,higherSpearman.
MeanRMSE .4295620623/.4821644003;meanSpearman .9430828244/.9367038410.
PairedmeanSEEDERRORdelta-.04044496056,conditionaldescriptiveCI[-.0431169015,-.0377394636].
Notensemble;NOTindependenttest/SOTA/originalOptimusweights;previouslyselecteddevelopment.
Defaultseed11/manifest/weights unchanged;no bestseedpicking. Sourcecodealloldmoduleskept.
Native6models*20kval verified,metrics/bootstrap recomputed,4variant32replays <=1.22e-6,
newformatagentmodel.predictpassed,166tests/RuffPASS. Registryv15same29entries addsstability
cardhash tooldGated37k11. Runner53ops addsrna.confirm.train/verify/summarize/verify-summary;
GPU0opt-inonlyrank/dev/confirmtrain,allother/defaultCPU;allocator8%,GPU1notused.
CatalogCLI v8=39sources addsGSM3130443 metadata_only/REVIEW_REQUIRED. GEO SOFT andpinned
Git treeinventoryonly;NOtargetCSV/labels/annotationtable ornewexperimentalpayloadsdownloaded.
Review LICENSES/Sample2019_Designed_Metadata_Review.md;planconfigs/research/rna_designed_evaluation_plan_v1.json
isMETADATA_REVIEW_ONLY_NOT_EXECUTABLE. Human/SNV/engineeredmixture,authenticcohortandgene/ref
mapping required;do NOT infercohortsfromsequence. Chemistry/CDS/schema/payloadSHA unresolved.
Sourceguardcorrectlyrejectsmetadata-onlytraining/fetch. Same study,notindependentlab.
Next:reviewboundedpayload+annotations andpinSHA,schema/readdepth/labelswithoutmodeloutput
feedback,overlap/familyfirewall,freezeALL6models thenzero-shotscorewithouttargetcalibration.
Alreadyviewed840/rank20k/development arenotnewblindtests. LOCAL_USE,publicationfalse.
IndependentplatformqueueRegadapter/researchsessions;NOactors/RL/endlessarchsweeps.

<!-- RNA_GATED_DEVELOPMENT_COMPLETE_02DEC -->
Latest docs/RNA_Gated_Development_v1.md;receipt artifacts/rna_development_v1/status.json.
New FROZEN research_rna_development.py selfhash+frozenrank/encoder/transfer/metrics pins;
DO NOT edit in-place;newversion/helper for next numericalstudy/seedconfirmation.
Prepared newdev fromparent260ktrain:highest-read20kvalidation,239887fit after113
exact/Hamming1 neighbors tovalidation+oldtestINPUTS excluded. NO oldtestlabels/scores parsed.
Protocol configs/research/rna_development_protocol_v1.json,hashlockedbeforetraining;
comparison configs/research/rna_development_comparison_v1.json. Fourfreshseed11trajectories:
short40k3epochsMAE.4680735263;long40k30epochs.3221347645;newgated37k30.2918371927;
referenceOptimus-style47468130epochs.3387588020. Bestepochs3/28/28/8. Allbudgetsfinished.
Gated37k37153params vs40065old(-7.27%);head16 andtwo full32channelgateddilated residuals,
convpathRF31(not totalnetworkRF;GN/readout alreadyglobal). Gateslearnedperchannel,notMoE.
Gated9.405%lowerMAEthanlong40k;13.851%belowreference at12.78xfewerparams. Delta-.0469216092,
descriptiveCI[-.0504627433,-.0433110256]. AllonSAMEdevelopment,checkpoint+archselection;
NOTindependenttest/SOTA/originalpublishedOptimusweights orMalinoiscomparison.
Referenceprocesshit100s after23epochs+1150partialbatches;resumedcurrentAdam/RNGstate
(notbest8,restartfalse)to30. 4freshfits,5trainprocesses;allrunsretained. CPUresume7+23==30bitexact;
CUDAexactnotclaimed. Short/longprefix numericalGPUroundoff maxMAE6.88e-8,CPUexacttested.
Nativeall20kvalrows/4models within1e-5,selectedpublic32paritypassed;savedmetricsrecomputed.
CPUforwardbatch2562threads median40k1.21ms/gated37k1.90ms/ref19.39ms;diagnosticonly,
new37kSMALLERbutCPUslowerthanold40k,moreconvcompute;no blanketlatencyclaim.
Selectedminimol-rna-gated37k-dev-v1 addedregistryv14=29logicalentries,oldcards/weightskept;
controlsavailablebyrunpaths/cards,notnewreleases. Sourcecatalogv7/38unchanged,no downloads.
Runner49ops withrna.dev.prepare/train/verify/summarize;explicitGPU0allowedonlyrank/devtrain,
allothers/defaultCPU. Checkpoints optimizer/RNG/best/current,atomiccompleteepoch;freshoutresume.
160tests/RuffPASS. LOCAL_USE,publicationfalse;sourceRNAcellHEK293T/eGFP/unmodifiedUrep1/50nt.
Nextpredeclared29/47seedconfirmation ofgated/ref usingnewversionwithoutbreakingthisruntime;
reviewexternaldesigned/humancohort/annotations,freezeindependent eval;old840/rank20kNOTtuning.
IndependentplatformqueueRegadapter/researchsessions,NOTactors/RL/endlessHPO.

<!-- RNA_FRESH_RANK_BENCHMARK_COMPLETE_02DEC -->
Latest docs/RNA_Author_Style_Benchmark_v1.md;receipt artifacts/rna_author_benchmark_v1/status.json.
New FROZEN research_rna_rank.py prepare/train/checkpoint-resume/freeze/evaluate/verify/predict.
Runtime pins itself +encoder/transfer/regression code;DO NOT edit in-place;newversionnext.
AuthorGPLnotebook read-only ignoredcache,commitd53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe,
not executed/imported/vendored;independent Torch architectural implementation,no externalweights.
Author-styleGSM435top280k bytotal_reads,top20ktest,full260ktrain. StableCSVrowties:
2497reads straddles20k;267straddles280k;unpublishedPKL/exactIDs unresolved=>NOTcertifiedauthorTest.
Authorhelper inverse scaler fits testlabels;weuseTRAINONLY. Pearsonr² vs determinationR²
separate. No inference that publishedcorrelation resultinvalid;no originalcheckpointcomparison.
Predeclaredconfigs/research/rna_author_style_protocol_v1.json,sha lockedbeforefits.
Two scientific fresh GPU0fits,seed11,3completeepochs,batch128,Adam.001,MSEstandardtargets,
Xavier conv/linear,zeroBias,bothsameupdates. No test/valcheckpointselection,HPO/teachers.
Tiny40065params MAE.4746409781/RMSE.6596893858/Spearman.9181331157/Pearsonr².8873991568;
Optimus-style474681params MAE.4083271352/.5693165937/.9437976584/.9221061383.
Small11.85xfewerparams but16.24%worseMAE;delta+.066313843,CI[+.061639961,+.071177721],NOwin.
Update loops8.63s/14.06s;wholetrainagents11.78/16.54s;sharedhostdiagnostic,nolatencyguarantee.
GPU0memory allocator8%,TF32off,2CPUthreads;noGPU1. OlderGPUsjobsnotstopped.
Atomiccomplete-epoch checkpoint model/Adam/shuffle/CPU+CUDA RNG/spec/data hashes;
--epoch-budget1 then --resume NEWout worksbitexactCPU1+2==3. CUDAexactresumeuntested.
Runner45ops:5rna.rank.*;explicitdevicecuda:0onlyrna.rank.train enablesGPU0,defaultsCPU;
cuda:1anddeviceotheroperationsrejected. Alloldnumeric/SFTmodulesunchanged.
Native32parityboth0,agent32parity0,saved20kmetrics/bootstrap/modelsverified;153tests/RuffPASS.
Registryv13=28logicalentries incl2freshmodels/ref;catalogCLI v7=38samepayloadsources.
Oldcards/weightskept. LOCAL_USE,no publication,rawdata/models/notebookignored.
Next: separatevalidationwithin260ktrain BEFOREnewlongrecipe/archstudies;current20kand840
already-scorednotHPOtargets;reviewdesigned/humanGSM443withannotations/familyoverlap,
auditexactauthorIDs,Regadapter/researchsessions. No actor/REINFORCE continuation.

<!-- RNA_REPLICATE_TRANSFER_COMPLETE_02DEC -->
Latest docs/RNA_Replicate_Transfer_v3.md;canonical artifacts/rna_transfer_v3/status.json.
Reviewed/fetched only GEO GSM3130435 (63726742bytes,sha23bbd468ff6c...);LOCAL_USE,
no authorcode/weights/GPU/newfit/calibration/publication. One download,ignoredcache.
Active research_rna_transfer.py schema_v3;strict50nt UTR-only,total_reads>=100,
finiteMRL[0,11] training-support range,CDSnotpresent(noappend). Version1 assumed59nt,
version2 used normalized total asreadcount:both rejectedallrows beforemodelmetrics.
Failedsource/test/plan snapshots archived under artifacts/rna_transfer_v1/v2;hashesverified;
onecorrectactive reader inrepo. Modelcode/weights fromprior successfulfrozenruntimes unchanged.
Fixedmodels/criteria frozenbefore scoring;exclude ALL originalraw351575identities and
Hamming<=1 neighbors,notonlytrain. Raw326033 ->QC308345;exact307449,HD1 56excluded;
840eligible,notrepresentativewholelibrary/nothomology-guarantee. Zero-shot3seeds+controls:
meanMAE new1.831232463 /oldCNN1.828383301 /MLP1.866259221 /Ridge1.840795527.
Primary >=2%gain+CIupper<0 FAILED;delta+.002849162,CI[-.006989833,+.012906896].
No confirmedtransferadvantage;allmodelSpearmanlow(~.13-.15). Do notcherrypick.
Posthoc measurement diagnostic244821sharedQCidentities:Spearman.901179744,
measuredMAE.847609480,signedrep1minusrep2+.787285988;NO fittedcorrection.
Novel840meanMRL4.819 vs targetQC6.475,distributiondifferent;biasalone notshown tofixfailure.
Cell metadata primaryHEK293T vslegacyHEK293 explicitlydocumented/exactsourceonly,
oldcontractsnotrewritten. CatalogCLI v6=38sources,registryv12=26sameweights withnegative
transferevidence;runner40ops adds rna.transfer.freeze/prepare/evaluate/verify.
146tests/RuffPASS;native32rowsall10models maxdiff0,recomputedmetrics/identitiesPASS.
Now-scored840 andold ownholdout NOT tuningtargets. Next RNA: freshauthor-splitbenchmark
onpublishedtrain withoutcurrentweights/warmstart (libraryoverlap!), reviewGSM3130443
human/engineeredannotations andnewuntouchedtest. Multiassaytraining requires separate
assayIDs/trainnormalization/groupfirewall. Independentplatformqueue:Regadapter,
researchsessions/durableoptimizerRNGresume. Do notresumeactorsorendlessvalHPO.
New transfer source ishashpinned;version beforefurthernumericaledits.

<!-- RNA_LONG_RECIPE_HOLDOUT_COMPLETE_02DEC -->
Latest docs/RNA_Long_Recipe_and_Holdout_v1.md;receipt artifacts/rna_long_recipe_v1/status.json.
New frozen research_rna_recipe.py (same40065params;fresh30epochs;first10identical then20cosine)
and research_rna_evaluation.py (collect/freeze/evaluate/recompute). Do NOT edit these numerical
modules in-place: source hashes pinned in saved models/lock; new versions for new recipes.
Protocol configs/research/rna_long_recipe_protocol_v1.json;collection specifies canonical
serial_seed11/recovery_seed29/serial_seed47 models. 3complete30epoch fits,seed11default.
Dev meanMAE .3860140051 vs .4105094827 (5.967%lower). Seven nonunitfit starts total:
3parallel walltime-incomplete27/27/28epochs,1serial orchestrator SIGTERM143 during29,
3canonicalfits. All preserved;technical audit;old partial histories exactly matchfinalprefixes.
Own24456rowtest opened after allmodel hashes locked and devgate. Test meanseedMAE:
new .3860394053,oldCNN .4115006004,MLP .5874278814,Ridge .7221583758.
6.19%/34.28%/46.54%lower;primary >=2% and bootstrapCIupper<0 passed.
Paired MAEdelta -.0254611951,CI[-.0270197177,-.0239109209],conditional3seeds/exactseqgroups.
All3matchedCNN/MLP seeds improved. No ensemble/best-seed selection/architecture change;
training budget3x. Ownhashholdout,notauthorbenchmark/homology/independentreplicate/SOTA.
Source-wide labelQC was already used at ingestion;finaltest labels read=True separately
from training. DO NOT continue HPO using this now-scoredtest;review new external data/split.
Nativevalreload all3,agent32paritymaxdiff0,holdoutmetrics/bootstrap recomputed,138tests/RuffPASS.
Registryv11default26logicalentries adds minimol-rna-seq-40k-long-v1 seed11 card;oldentrieskept.
Runner36ops adds rna.recipe.train/verify/summarize and rna.evaluation.freeze/run/verify.
NoGPU/downloads/publication;LOCAL_USE rights unchanged. Next: reviewedRNAreplicate/context,
externalmatchedbenchmark,Regadapter,agent sessions and durable optimizer/RNG jobresume.

<!-- RNA_ENCODER_STABILITY_COMPLETE_02DEC -->
Latest docs/RNA_Encoder_Stability_v1.md. New versioned research_rna_series.py,
strict protocol configs/research/rna_encoder_stability_protocol_v1.json pins base report,
seed11 reused + only new29/47; same architecture/data/recipe/10epochs/45secCPU2.
Canonical artifacts/rna_encoder_stability_v1/train_agent_run/series.
CNN MAE11/29/47=.4051644463/.4084332110/.4179307908;
mean .4105094827, sample std .0066315961; all below fixed MLP.5877919676/Ridge.7246766471.
40065params; new loops33.93/34.03sec; whole train agent75.28sec. Best epochs10/10/8.
Native reloads/source/controls/aggregate verification; no best-seed selection/default change,
ensemble/test/GPU/new downloads/publication. One shared development with val checkpoint selection;
NOT independent-data CI/SOTA. Registryv10default25entries, adds CNN stability evidence hash;
runner30ops including rna.series.run/verify; model.predict accepts encoder-seed-v2.
127tests PASS/Ruff PASS;full24522rows/seed reload and32agentinference parity maxdiff0.
Compared old3seedMLP mean .5909406330 vsCNN .4105094827:30.53%lower,eachmatchedseedbetter;
samebundle/samedev,not external validation. Receipt artifacts/rna_encoder_stability_v1/status.json.
Frozen v1 numerical/SFT/series modules unchanged. New runtime also source-pinned;
version before edits. Next: Reg adapter, agent sessions, independent evaluation/release protocol,
reviewed endpoint expansion; no automatic continuation of this validation search.

<!-- RNA_SEQUENCE_ENCODER_COMPLETE_02DEC -->
Latest docs/RNA_Sequence_Encoder_v1.md;protocol configs/research/rna_encoder_protocol_v1.json.
New module research_rna_encoder.py experiment/preflight/train/verify/predict. Own fresh
CNN onehot4x50,24channels,k7stem,depthwise k5/dil2residual,positionhead32;40065params,
NOT initialmanualestimate40165(corrected before scientific fit).46.86%fewer than MLP75393.
One scientific fit,full196526train/24522val,same targetstats/loss/AdamW.001/.01/batch256,
seed11,max10epochs/45secCPU2.10epochs completed,best10,32.75s update/val loop.
MAE.405164/RMSE.563917/Spearman.871156 vsMLP.587792/.819967/.784106,
Ridge.724677/.971264/.693837.31.07%lowerMAEvsMLP,44.09%vsRidge;one dev seed,
NOT independent test/SOTA/folding/endogenous RNA. Same fixed reporter/cell/chemistry50nt.
Native reload all24522rows passed,public32batchparitymaxdiff0.0. CPUforward slower
thanMLP;encode+forward timing similar onhost,diagnostic only,no speed guarantee.
Canonical artifacts/rna_sequence_encoder_v1/train_agent_run/model,report/card/weights,
input.jsonl,verify/predict/preflight/experiment agentprobes. No GPU,newsource,publication.
Registryv9default25logicalentries inclplanned,addsminimol-rna-seq-40k-v1 LOCAL_RESEARCH_CANDIDATE;
MLP remains available and old3seed evidence NOT attached to newCNN. Runner28ops.
118tests PASS/Ruff PASS. Frozen old numerical/SFT/series modules unchanged.
New RNA encoder runtime pins itself + old numerical modules;version before edits.
Next independent tasks:Reg adapter,predeclared RNA CNNmulti-seed confirmation,
independent evaluation/release protocol;expand reviewed endpoints,not endlessvalHPO.

<!-- REGRESSION_THREE_SEED_STABILITY_COMPLETE_02DEC -->
Latest docs/Regression_Stability_v1.md;protocol configs/research/regression_stability_protocol_v1.json.
New versioned module research_series.py uses frozen regression helpers,seed11recipe
reproduction tested.6successful newfits29/47,original3seed11 reused;no default change,
best-seed selection,ensemble,test,GPU,download or publication. Same full data/recipe.
Canonical artifacts/regression_stability_v1_verified/series:9models total incloriginals.
MAE mean/sample_std:solub1.018242/.021020,lipo.567663/.005930,RNA.590941/.005410.
All9individualpointMAE below matched Ridge;same dev split,valcheckpointselection;
not independent data-set CI or SOTA.6new seed model native reloads and aggregates verified.
One failed technical serialization attempt preserved artifacts/regression_stability_v1:
2fits before failure;scalar JSON fix only;repeatedsolubweights/predictionsbit-identical.
Total8nonunitnewfits thisstage,6infinalmatrix;no metric-based trial exclusion.
Registryv8default remains24logicalentries,same3defaultseed11cards,adds stabilitypaths/hashes.
Runner24ops includes ml.series.run/verify;model.predict accepts seed-v2schema;
hubmodels exposes local_stability_verified.114tests PASS/Ruff PASS.
FROZEN:research_series.py pins itself + research_regression.py,whose dependencies
remain pinned;all prior runtime source/files preserved. Failed attempt code snapshot local.
Next distinct architecture:compact RNA sequence encoder with fixed data/compute and
MLP/Ridge controls;then Reg adapter and separate independent evaluation/release protocol.

<!-- OWN_COMPACT_REGRESSION_SERIES_COMPLETE_02DEC -->
Latest stage docs/Compact_Regression_Series_v1.md,protocol configs/research/regression_series_protocol_v1.json.
New module minimol.research_regression experiment/preflight/train/predict/verify;
new Experiment binds frozen R1 dataset/task bundle,old baseline experiment retained.
Frozen research_specs/data/SFT/numerics unchanged. FeatureNN:Mol Morgan1024+8RDKit
train-scaled descriptors;RNA fixed direction50ntposition/kmer520.128-64-1 LN/SiLU/drop.1,
SmoothL1 on TRAIN standardized targets,AdamW.001/.01,batch256,seed11,CPU2.
Full curated datasets,no subsampling:solub4435/983,lipo2940/420,RNA196526/24522.
All fresh weights,no external teachers/pretraining/GPU/download/test/publication.
Actual artifacts artifacts/research_regression_v1/*_run/model:
solub140929params,MAE1.042452 vsmatched Ridge1.420535(-26.62%);
lipo140929params,.566034 vs.703743(-19.57%);
RNA75393params,.587792 vs.724677(-18.89%).All one development seed with valcheckpoint
selection;NOT SOTA/independent test. RNA scope fixed reporter/cell/chemistry50nt only.
Full val reload+public inference verified,cards/context/source added. Registry v7 default24
logical entries incl planned/old;3new LOCAL_RESEARCH_CANDIDATEs,not public releases.
Runner22ops includes regression experiment/preflight/train/verify +model.list;generic
hub/model.predict dispatches regression schema.109tests PASS/Ruff PASS.
New runtime pins research_regression.py + frozen R1/Hub feature/assembly sources.
Next:bounded multi-seed/independent quality assessment;RNA sequence encoder,Reg adapter,
additional reviewed endpoints. No endless sweeps or actor followups required.

<!-- GENERIC_RESEARCH_SFT_COMPLETE_02DEC -->
Latest stage docs/Research_SFT_Backend_v1.md; native module minimol.research_sft
lock-base/preflight/train/verify/generate,4agent ops added,total17. CPU agentrunner;
native explicit CUDA supported but not tested; no QLoRA/DDP/resume in this backend.
Completion-only native chat template with exact prefix/no truncation,padding=-100.
Train source replay before fit; no validation/private targets parsed in SFT fit/generation.
Local Qwen2.5-0.5B snapshot060db6499f32faf8b98477b0a26969ef7d8b9987,Apache2 reviewed
at pinned card. No weights downloaded/GPU/test/publication. Source LOCAL_USE remains.
artifacts/research_sft_v1:AMES pilot32availabletrain/8val,2optimizer updates CPU5.151s.
Base494032768+LoRA270336=494303104params;trainprobeNLL2.071671->1.973687;
native reload maxlogitdifference0.0,basefilesunchanged. Important exposure audit:
seed11 draws index4twice =>ONLY1unique actually used example,not training on32.
Base and adapter both0/8validnumericJSON at16tokens,NOT_SCORABLE/metrics=null;
technical smoke only,not useful biological LLM or quality gain. No generation retries/repair.
105tests PASS/Ruff PASS,unit random-init Qwen2 fixture distinct from biological results;
same preflight also tested for directional RNA regression.
FROZEN RUNTIME:research_sft.py pins itself + research_data.py/research_specs.py/
decision_lora.py. Version before changes; existing adapter reload must remain usable.
research.py runner may evolve. Next priority own Mol/RNA neural regression/sequence,
unified model cards/inference,Reg contracts; substantive SFT is a separately budgeted pilot.

<!-- REAL_RESEARCH_TRAINING_DATA_02DEC -->
Latest stage docs/Research_Training_Data_v1.md, module minimol.research_data export/verify/score.
User prioritizes useful own model series across domains, not mandatory SOTA everywhere.
Real measured/fitted numeric targets only; chat train has assistant target, validation
prompts have no assistant,private targets separate. No generated reasoning/teacher labels.
Stable IDs/provenance/context/units retained,hash-based limits,source replay verifier,
train-only loader; no test Parquet parsed. No new models/GPU/source download/publication.
artifacts/research_chat_v1:AMES5076/726,EGFR693/66,RNApilot4096/512 of196526/24522.
Strict ID-aligned scorer for ML and LLM JSON responses:missing/invalid =>no metrics,
full coverage required,range/finite/boolean/duplicateJSON checks. Runner13ops includes
data.export-chat/data.verify-chat/model.score-task; actual agent CLI probes pass.
Old AMES predictions reproduce AUROC.851402/Brier.177110; no quality improvement.
EGFR rawnM Ridge MAE122.433796 vsconstant39.166667,negative baseline not product.
RNA512pilot MAE.679870 vsconstant1.011403;trainedfull196526,NOT matched-data LLM
comparison or improvement over fullvalMAE.724677. Model/data exposure recorded.
99tests PASS/Ruff PASS. LLM NOT trained on new export; generic SFT trainer not yet
integrated,legacy Decision LoRA has distinct contract. Next R3 common SFT adapter,
own neural regression/sequence backends,Reg contracts; VLM needs reviewed images.

<!-- RESEARCH_CONTRACTS_AND_OWN_MODELS_01DEC -->
User reconfirmed own ML model series is a required product line alongside agent research env.
Latest stage docs/Research_Contracts_v1.md; module minimol.research_specs:
DatasetSpec/TaskSpec/ExperimentSpec/ArtifactManifest,inspect/preflight/run/verify/schemas.
Molecule/RNA adapters preserve reviewed rights/context/units/source hashes/splits;
no test labels parsed. Exact input/entity/group overlap rejected. Only point measured
or experimental-fit targets,one assay/unit; no censored/synthetic labels in v1.
Three experiment backends:molecular_baseline,rna_ridge,molecular_mlp. MLP reference
report SHA fixed before training; seed11/CPU2,wall60/train30/max10 defaults.
Authoritative artifacts artifacts/research_contracts_v1_verified:3contracts/3fullruns,
native reload parity32rows each,88tests PASS/Ruff PASS. Preliminary earlier local
builds preserved separately, not authoritative; no HPO or superiority claim.
Own AMES MLP561153params reproducesAUROC.851402; RNA Ridge521 MAE.724677;
EGFR rawnM MAE122.433796,NOT comparable to pIC50 MAE.452.
Runner now10ops including data.contract/ml.neural. All numerics/frozen bases preserved.
No new source/GPU/heldout/publication. No registry inflation for repeated model fits.
Next R2 real molecule/RNA text/chat export from contracts,then LLM/VLM-specific
backends and expansion of our ML architecture series. No actor followup required.

<!-- RESEARCH_ENVIRONMENT_DIRECTION_01DEC -->
User explicitly corrected scope: research environment for external agents across
bio/molecules, ML/LLM/VLM and general research. No actor/REINFORCE requirement.
Current primary plan docs/Research_Environment_Plan.md supersedes historical queues.
Implemented minimol.research tools/plan/run with8typed existing operations, CPU2,
walltime1..300s, structured requests/logs/receipts and invocation-only timeout cleanup.
Actual catalog/profile/EGFR baseline CLI runs verified;72tests PASS/Ruff PASS.
Artifacts artifacts/research_environment_v1. No GPU/new source/test/publication.
LLM LoRA remains separate existing workflow; VLM backend is NOT implemented.
Next R1 common DatasetSpec/TaskSpec adapters for molecule/RNA, then R2 data export
and R3 training backends. Do not follow actor/OOF followups in historical notes below
as the platform queue. Existing models/experiments preserved.

<!-- TOX21_ACQUISITION_ACTOR_COMPLETE_V1 -->
Latest stage docs/Tox21_Acquisition_Actor_v1.md; protocol configs/hub/panel/acquisition_v1.json.
New module panel_acquisition.py implements train/calibration-only actor, native act/verify.
600episodes seed11,~3.39s loop+calibration, frozen raw ensemble; actor449params,
pipeline893285=892836+449. No predictor fit/data/GPU/test/publication.
181train pools/36calibration pools,8candidates/12queries,complete measured3assay
profiles, one scaffold representative. Actor600 checkpoint selected on calibration only;
selection+weights sealed before validation pools read. Train predictor probabilities
are IN-SAMPLE (not OOF), historical base checkpoints used validation.
Same28validation pools/all7strategies/curves0..12 replay-verified.
Learned accuracy .982143/Brier .017679/coverage .272321 vsuncertainty
.986607/.013688/.316964. Negative result, no automatic promotion or retry.
Calibration gain did not transfer. Noquery Brier train/cal/val .058086/.098634/.140834;
profilepositive .14917/.10417/.18304; descriptive shift, no causal proof.
68tests PASS/Ruff PASS,public act CLI works; hub predict explicitly rejects actor.
All artifacts ignored in artifacts/tox21_acquisition_v1; registry remains21.
Next distinct protocol:scaffold-OOF predictor features, measured-train counterfactual
action-value supervision,calibration-only uncertainty fallback and independent evaluation.
Do not silently re-run/tune current seed/protocol against validation to claim a win.

<!-- TOX21_GROUP_CALIBRATION_COMPLETE_V3 -->
Latest stage docs/Tox21_Group_Calibration_v3.md; protocol configs/hub/panel/group_calibration_v3.json.
No new network fits/data/GPU/test/publication. Preserve all frozen v1/v2 and v3 modules.
All three seeds + uniform ensemble: inverse-scaffold calibration fit, dual row/group
OOF Brier guard, decisions sealed before validation; all four exported, no winner promotion.
Ensemble marginal Brier .053728 -> .053572; seed11 .054535 -> .053438;
seed29 .054348 -> .054299; seed47 identity. Tiny point edge over LogReg .053626,
NOT robust superiority/test evidence. Ensemble3 892837params, NOT one298k model.
Important negative: decision uncertainty ensemble3_v3 accuracy .977679 vsold .986607,
profile Brier .021704 vsold .013438: marginal calibration gain did NOT improve decisions.
First raw ensemble replay: accuracy .986607, coverage .316964 vsold .241071;
profile Brier .013688, no accuracy/Brier superiority. All6strategies/curves0..12 replay-verified.
Five matched benchmarks in artifacts/tox21_group_calibration_v3,64tests PASS/Ruff PASS.
Panel/hub predict both accept minimol_panel_group_calibration_v3. Registry remains21.
Next: predeclare train/calibration-only measured-panel acquisition pilot and profile
objective; no actor fitting on current validation pools; joint profile model vs independent
heads needs separate protocol. Avoid more validation-driven calibration sweeps.
Full metrics/limits/protocol/commands/next execution steps are in stage doc.

<!-- TOX21_SEEDS_CALIBRATION_COMPLETE_V2 -->
Latest stage docs/Tox21_Calibration_Seeds_v2.md, protocol configs/hub/panel/followup_v2.json.
Only2new actual network fits29/47, seed11 reused. No old frozen model/data modules edited.
artifacts/tox21_followup_v2:3single calibration wrappers + ensemble3 +4matched
benchmarks. No test/heldout/GPU/publication/new acquisition RL. Source catalog remains37.
Registry default model_series_v6.json21 (adds raw ensemble + experimental single11CV wrapper).
Calibration GroupKFold3/scaffold on calibration ONLY; identity/temperature/Platt,
>=1%OOF Brier gain and descriptive group bootstrap upper<0 to switch identity.
Selection.json sealed BEFORE validation table read; checkpoint selection still used val.
Chosen models mostly identity/3-4Platt; temperature no real head selected.
Raw AUROC11/29/47:.823910/.829833/.815844, mean.823196, sample std.007022.
Mean raw Brier.054615 vs selected.055013: CV-selection STILL worse than raw.
Fixed uniform raw ensemble AUROC.830232/Brier.053728, THREE297612nets=892836params.
Calibrated ensemble Brier.054226,total892844=892836+8scalar params.
Raw ensemble operational artifacts/tox21_followup_v2/ensemble3_raw (no calibration),
panel/hub predict routes. Do NOT call this one298k model or count ensemble fourth seed.
LogReg v1 Brier.053626 remains slightly better than raw ensemble; no all-metric/SOTA win.
On same28pool/12query benchmark selected ensemble uncertainty accuracy.986607,
same oldv1; logical certificate coverage.294643 vsold.241071, descriptive delta
CI[.022321,.084821]. Both predictor+calibration changed, no component attribution.
Raw comparator did NOT get a separate decision benchmark; don't conflate regimes.
Major diagnosis:largest scaffold calibration1436/2191=65.54%, train85/3826=2.22%,
val43/656=6.55%. Possible transfer issue, not established causal explanation.
Next calibration work:predeclare group weighting/calibration-only CV; don't tune test.
Runtime pins panel_calibration_v2.py/panel_followup.py/panel_raw_ensemble.py and
all bases; version source before edits. Old v1 source/modules still preserved.
No automatic winner promotion; all negative results and all seeds retained.
Verification60tests PASS/Ruff PASS,4replays,21manifests,raw metrics recomputed
through saved inference,old runtimes preserved.
Receipt artifacts/tox21_followup_v2/status.json; tests.xml alongside.


<!-- TOX21_MEASURED_PANEL_COMPLETE_01DEC -->
Latest completed stage: docs/Tox21_Measured_Panel_v1.md. Original NIH Tox21
TRAINING-only ZIP2,627,177bytes SHA024a3ae2690bcd4a593e6e0b10b455470b9bcb1d8f299dd36f220a250181517b.
Reviewed LOCAL_USE for narrow nih.tox21_training2014, LICENSES/Tox21_Training_Panel_Attribution.md.
Original broader nih.tox21_panel and epa.toxcast_panel still REVIEW_REQUIRED.
Sources default sources_v5.json37; models model_series_v5.json19, prior entries preserved.
Official test/final NOT downloaded. Fresh predictor, no old/external weights/data.
Raw11764SDF:3invalid/675unsupported;11086validrecords ->7363entities,
3723redundant source rows merged,546discordant assay cells unknown (not zero/vote).
Data data/processed/tox21_panel_v1: train3826/calibration2191/validation656,
heldout690NOTmaterialized. Own scaffold hash65/15/10/10; not official split.
Ingestion sees rawsource labels forQC/aggregate audit; no never-inspected holdout claim.
Recipe configs/hub/recipes/tox21_training_panel_v1.json rebuilds IDENTICAL assembly SHA.
Model artifacts/tox21_panel_v1/model: fresh297612params/12heads, maskedBCE,
seed11/max30epochs/120secCPU, best8 of14full. MacroAUROC.823910 vsLR.810155.
Platt on separate calibration: macroBrier.059119 WORSE than raw.054535;
LR.053626. No all-metric superiority, no Chemprop/DeepTox/SOTA claim.
Do not replace preregistered calibrated benchmark predictor posthoc to improve numbers.
Panel environment uses measured complete SR-ARE/SR-MMP/SR-p53 subset,
profile OR(anyactive), not clinical toxicity/safety or simultaneous same-cell assay.
Validation327complete rows/225groups ->28disjoint pools*8=224candidates.
Budget12 simulated unit-cost queries vs24full-panel cells, not real lab prices.
Accuracy includes queried measurements: uncertainty.986607, random20repeat.929911,
profileInformation.977679; predictor0query.830357, majority.816964.
No new trained acquisition policy in this benchmark; no learned-policy advantage.
Logical certificate coverage vs point accuracy is separate: uncertainty.241071,
fixedorder.53125; certificate is recorded-label logic, NOT calibrated confidence.
Joint profile p=1-product(1-phead) independent-assay heuristic, not validated joint calibration.
Runtime CLI python -m minimol.hub.panel fetch/build/train/predict/benchmark/verify-replay;
minimol-panel after install. Hub fetch/lock/recipe/build/verify/profile/predict routes integrated.
Preserve panel_data.py/panel_model.py/panel_env.py/panel_benchmark.py source pins;
use versioned changes. Existing Hub/RNA/Reg/Studio learned runtimes unchanged.
Next: calibration/identity ablation by calibration-only CV, fixed-seed robustness,
strong external predictor controls, then learned policy only with explicit
accuracy/deferral/cost objective and comparison against uncertainty/info/certification.
56tests PASS/Ruff PASS, real fetch fullSHA, identical recipe, CLI+native reload/replay verified.
Receipt artifacts/tox21_panel_v1/status.json; tests.xml alongside. No GPU/publication.
Earlier coverage NO-GO refers to old4endpoint dataset, not this new measured3assay panel.


<!-- DOMAIN_PANEL_COVERAGE_REVIEW_30NOV -->
Latest focus: docs/Domain_Coverage_and_Next_Benchmark.md and
configs/hub/domain_coverage_v1.json. Targeted primary-source review, NOT
systematic proof of novelty. Current ADMET/DNA/RNA/acquisition domains have
substantial prior art (TDC/Chemprop/Malinois/Optimus/RiboNN/MolPAL/CARA/PMO).
Do not claim budget/multitask/RNA binding/abstention is a vacant new topic.
Implemented CLI python -m minimol.hub.studio coverage ASSEMBLY --out REPORT.
Real measured-panel audit artifacts/studio_coverage_v1/measured_panels.json:
train8826molecules/9525labels,680multitask,2complete4endpoint panels;
val2165molecules/2192labels,27multitask,0complete4endpoint panels.
Complete4endpoint replay NO-GO, missing labels cannot become measured truth.
Even AMES+solubility val22molecules/8scaffolds, solubility+lipo5/3.
Default source catalog sources_v4.json36; prior34unchanged.
New nih.tox21_panel and epa.toxcast_panel metadata_only REVIEW_REQUIRED,
payload-unpinned, not fetched, no use/license/redistribution approval granted.
Model registry remains model_series_v4.json18. Existing trained runtimes untouched.
Next: review/pin one real multi-assay panel, shared split+calibration protocol,
then candidate+assay selection/deferral with measured ground truth and matched
random/greedy/diversity/cost-aware uncertainty or BO/learned controls.
Costs synthetic unit costs until real lab-cost evidence; no clinical claims.
Compact quality/cost/transfer is a research hypothesis, not a proven novel niche.
Verification48tests PASS/Ruff PASS, real CLI measured coverage audit, source
review gates and old recipe/runtime verified. Receipt artifacts/studio_coverage_v1/status.json.
No new training/GPU jobs in this review stage. Previous entries below are history.


<!-- STUDIO_MULTITASK_POLICY_COMPLETE_30NOV -->
Current active stage completed: shared molecular encoder + first trained acquisition policy.
Read docs/Studio_Molecular_Acquisition_v1.md. New CLI python -m minimol.hub.studio
(build/train/policy/predict/evaluate-policy); minimol-studio entrypoint after install.
No GPU allocation or changes to existing Reg/RNA/AMES model runtimes.
Default sources_v3 remains34; default model registry now model_series_v4 (18).
Studio assembly data/processed/studio_v1/molecular4: global train exclusion
against ANY source validation/test exact identity/scaffold. Missing labels masked,
regression means/std fitted on train only, no pooling of endpoint units.
AMES2848/726, hERG316/63, solubility3855/983, lipophilicity2506/420 train/val.
3376extra global train-quarantine;9525labels/8826unique train molecules.
Own multihead296580params artifacts/studio_v1/molecular4_checked, fixed seed11,
30epoch/60sec cap per fit, min10/patience6, joint best epoch3 of10.
Matched singles296193each, fixed LogReg/Ridge controls, same filtered data.
Joint/single AUROC AMES.856838/.847877, hERG.857713/.771277;
MAE solubility1.294602/1.282324, lipophilicity.694286/.672772.
Paired intervals joint-minus-single cross0 for all four. Do not claim robust
joint superiority or compare new AMES train directly with old5076-row pilot.
Acquisition artifacts/studio_v1/acquisition_solubility:289policy params on top
of frozen296580predictor, REINFORCE600train episodes, query4/pool16.
27scaffold-disjoint measured validation pools, one label-blind representative/group.
Random20repeat regret1.29750; greedy.05927; diversity.03767; learned.05927.
Learned policy ties greedy, does NOT show added advantage. No automatic retry/HPO.
Validation does not update policy/encoder. Stop/abstain not learned; fixed4query.
Replay accepts only checksum-pinned validation bundle, not arbitrary test/eval data.
Cross-source val/test overlap found (e.g.54solubility-val identities in AMES-test).
Global TRAIN firewall does not establish cross-source val/test independence.
No test scores or official leaderboard claim; agree joint eval protocol before test.
LOCAL_USE terms retained. No publication or external messages. New raw/prepared,
checkpoints, rollouts and private outcomes remain ignored caches.
First model-out molecular4 failed only report JSON serialization for constant
Spearman NaN; same-seed retry molecular4_checked canonical, no HPO/extra seed.
Next: fixed-seed stability, task-specific adapters for negative transfer, measured
policy advantage before longer RL; RNA/LLM/generation/protein separate next work.
Verification45tests PASS/Ruff PASS; recipe configs/hub/studio/assembly_v1.json
rebuilds identical assembly/hash; real CLI inference/policy replay and old AMES/RNA
artifacts verified. Status artifacts/studio_v1/status.json; prior entries below are history.
Do not casually edit multitask.py/acquisition.py: saved runtimes pin code SHA.


<!-- HUB_RNA_NEURAL_COMPLETE_30NOV -->
Current focus: data/source hub + compact own models + environments.
Completed RNA GEO connector and one fixed short CPU AMES neural pilot.
Read docs/Hub_RNA_Neural_v1.md before further experiments.
Default catalogs: configs/hub/sources_v3.json (34), model_series_v3.json (16,
including 4 planned). All v1/v2 records/artifacts preserved.
RNA: GSE114002/GSM3130436 unmodified-U/eGFP replicate2 only, 32MB SHA-pinned.
Source LOCAL_USE per LICENSES/Sample2019_GEO_Attribution.md, no GPL import.
351575 raw ->245504 QC; directional50nt ACGT spelling of RNA, min100reads,
CDS suffix checked. No RC/chemistry/replicate pooling. Own exact hash80/10/10,
not author benchmark; train196526/val24522, test24456 not materialized.
Recipe configs/hub/recipes/sample2019_egfp_unmod_rep2_v1.json pins rna.py.
Ridge521 params: MAE0.724676773, RMSE0.971263705, Spearman0.693836993,
constant MAE1.040772029. Artifacts artifacts/hub_rna_v1/egfp_unmod_rep2.
AMES MLP561153 params, one fixed recipe seed11, BCE/AdamW, batch128,
CPU2threads, max40epochs/120seconds, stopped patience after10 full epochs,
best epoch1. Canonical artifacts/hub_neural_v1/ames_pinned:
AUROC0.851401914 vs LogReg0.789584404; AUPRC0.897040875 vs0.841711087;
Brier0.177110493 vs0.195570308. Descriptive paired scaffold-bootstrap
AUROC delta CI[0.037526,0.085624]; Brier delta CI[-0.037216,0.001393]
crosses0. Development-selected single seed, not test/SOTA/release proof.
Technical same-seed repeats ames/ames_final are preserved, unregistered;
do not count them as independent confirmations or use their old runtime pins.
New CLI neural/rna-baseline, schema-dispatched predict, RNA-aware build/fetch.
RNA compare/env explicitly blocked pending task-specific runtime, not DNA edit.
Do not edit hub/learning.py: existing predictors pin it. Do not edit rna.py or
neural.py casually: recipes/model runtimes pin their source SHA; version first.
Next bounded steps: fixed AMES seed confirmations29/47 (no HPO, no test),
one directional RNA CNN against saved full-train Ridge, then RNA selection-env.
No GPU used, no changes to Reg trainers/inputs or existing running jobs.
Verification:37tests PASS, Ruff PASS, real CLI inference both new models,
four old v2 predictors preserved, source/model/assembly SHA verified.
Receipt artifacts/hub_rna_neural_v1/status.json; tests.xml alongside.
The v2 status below is retained history; v3 defaults supersede its defaults.


<!-- DATA_HUB_V2_COMPLETE_30NOV -->
CURRENT FOCUS remains dataset/source hub + own models + env, not Reg alone.
Hubv2 implemented: metadata-only ChEMBLdiscovery, datasetprofile, fixed CPU
compare. Defaultcatalog configs/hub/sources_v2.json33entries; defaultmodel
registry model_series_v2.json14entries(3Reg/7CPUbaselines/4planned). v1preserved.
Discovery scanned all18381EGFR37metadata rows, no outcomes/SMILES/modelscore
in source selection; selected975clean rows assayCHEMBL5736995, confidence9,
no explicitvariantsequence. SameequalityIC50/nM/bindingtype only, no assaypool.
Newsource chembl.egfr_ic50_5736995, recipe egfr_5736995_v1.json, fullsnapshot
data/raw/hub_v2/chembl_egfr_5736995. AfterQC/trainquarantine693train/66val,
153/29scaffoldgroups,59valmolecules.113testrowsnotmaterialized.6conflicting
valentity/assaygroups/12rows keptunchanged; alternativeATP/enzymeconditions
not mappedperrow. Do not claim homogeneousidenticalconditions/newproteins.
Secondcohort AMES5076train/726val,2169/218groups, cachedTDCsource not refreshed.
Datasets data/processed/minimol_hub_v2/{ames,egfr_5736995}; recipes in configs.
CPUfixed Ridge/Logistic vsExtraTrees256/minleaf2/seed11/njobs2, no HPO/newGPU:
AMESlinearAUROC.789584/AUPRC.841711/Brier.195570 vs trees.711215/.754161/.245904.
EGFRpIC50linearMAE.452093/RMSE.608106/Spearman.422457 vs trees.528284/.721349/.395099.
Treesworse, no promotedwinnerorhypersearch. All4models SHA/inference verified;
singleknownassay/target only. PairedMAE/BrierCI descriptive, nottestscore.
CLI discover-chembl/profile/compare and models--registry added. V1featurecode
unchanged, oldmodelpredictionparity retained. Source/model catalogs versioned.
Reports/profiles artifacts/hub_expansion_v2; docs/Hub_Expansion_v2_Result.md,
protocol doc and LICENSES/ChEMBL_Hub_v2_Attribution.md. Receipt status.json.
33relevantCPUtests/RuffPASS; partialscan cannotselect and release-driftblocked;
allsource/modelhashes,4savedmodelsinference and oldReginputs verified.
Ingestion sees rawsource outcomes forQC; CPUtrain/compare/profile do not open
preparedtestlabels; no testmaterialization/selection/officialleaderboardclaim.
All data/models remain ignoredLOCAL_USE, nopublication/newneuralrelease/GPUjob.
ExistingRegjob not cancelled or given additional experiments. Its frozeninputs
must stay intact; hub remains the main project direction. Next: reviewed new
modality/multitarget adapters and row-level assaycontext, then a separately
budgeted compactMolpilot versus these fixedbaselines, no endlessEGFRHPO.
<!-- END_DATA_HUB_V2_COMPLETE_30NOV -->

<!-- DATA_HUB_PRIORITY_AND_V1_30NOV -->
CURRENT USER DIRECTION: Minimol = dataset/source repository + reproducible
preparation/training recipes + series of own models + environments. Do not
narrow the whole project to Env or the Malinois race. User explicitly asks to
implement the data foundation. V1 implemented src/minimol/hub/, CLI
python -m minimol.hub; consoleentry minimol-hub afterpackageinstallation.
README/pyproject updated; old src/minimol/cli.py and source/license registry
preserved. README/pyproject verified NOT frozen in existing Reg plan beforeedit.
Catalog configs/hub/sources_v1.json has32entries:22TDC endpoints, SatMut,
one reviewed ChEMBL37 singleassay,8discovery/reviewrequired entries. Not all
internet sources; discovery record != trainingready or liveavailability.
Commands list/show/models/check/fetch/lock/recipe/build/verify/baseline/predict/env.
Reviewrequired/metadataonly/unpinned inputs blocked; symlink/cacheescape,
source SHA/recipe/codepin/artifacttampering checks. No automatic allsourcecrawl
or scheduledrefresh. Localfetch is explicitly cachedsnapshot, not upstreamrefresh.
BoundedChEMBLnetworkconnector checksreleasebefore/after and sameassay/target/
measurementtype/equality/nM; primarysource license review separate
LICENSES/ChEMBL_Hub_Snapshot_Attribution.md. CatalogLOCAL_USE, no redistribution
or modelweightlicenseapproval. OldfrozenCSV not changed.
Three actualprepared datasets data/processed/minimol_hub_v1/{lipophilicity,
satmut,chembl_egfr_ic50}; recipes configs/hub/recipes/*_v1.json embedpinnedlocks
and preprocessinghashes. Preserve exactsource payload; no syntheticfallback.
Counts2940/420,22270/2360,34/2 train/val. ChEMBL source50rows->39afterQC,
3generatedscaffoldtestrowsnotmaterialized. Baselineingestion sees source test
outcomes fornormalization/QC; this is NOT sealedholdout. CPUfit/selection reads
onlytrain/val. Evalrowsleftintact, train-onlyoverlap/conflictquarantine, exactRC/
family/scaffoldaudit (acyclicexactidentityfallback, not allnear-similarityproof).
Three CPUlinearbaselines2060params each in artifacts/minimol_hub_v1/{source}/:
lipomae.7862999, SatMutmae.2164486/Spearman-.08486 (WEAK), ChEMBLpIC50mae1.8511
onONLY2valrows (TECHNICALSMOKE, not qualityevidence). No neuralreleaseclaim.
Modelseries configs/hub/model_series_v1.json:3preservedownReg,3CPUbaseline,
4PLANNED families; actualmanifesthashesverified; planned != trained.
CLI/APIpredictions match exactly for3domains. Eightrealenvsmokeepisodes/32
queries exportedfromfinalassemblies, randomnotexpert. Baselinepublictrainmedian
forMol/reference0forEdit; rawmeasuredoutcomesprivate; validationfirewallretained.
No LLM/RL or newGPUtraining byHub. Existing3.60MRegjob stays separatelyactive,
frozeninputsverified intact. Do not start moreRegexperiments bydefault.
25relevanttestsPASS/RuffPASS. HTTPTestClient sandboxrunhung and was terminated
onlyitsPID464309; boundednativeCPUrerun25PASS. No productcode workaround.
Data/modelcacheallgitignored. Stagingdatasets/models CREATEDTHISSTAGE cleaned;
finalrawHubcache/sourcelegacydata retained. No externaldata/weights publication.
Docs docs/DATA_HUB.md; completionreceipt artifacts/minimol_hub_v1/status.json,
includes source/code/model/recipehashes, actualmetrics and limitations. ChEMBL
URLhealth200 separatetimestampreport, not blanketavailabilityclaim.
NEXT: add useful reviewed sources/adapters with source-specificunits/context,
larger molecule-target sample and targetsequence/familysplit beforemultitarget
claims; continue ownMol/Editmodels aftercorrectbaselines. Env is a consumer,
not wholeproject. No unboundedfetch/HPO/newGPUbudget/automaticpublication.
Older narrowerEnv/Reg priority blocks below are historical and superseded.
<!-- END_DATA_HUB_PRIORITY_AND_V1_30NOV -->

<!-- PLATFORM_ENV_PRIORITY_30NOV -->
CURRENT USER PRIORITY: stop centering project development on the Malinois race;
develop Minimol as an environment for molecules and biology. Versioned plan
docs/Minimol_Env_Next_Stage_2026_11_30.md. Existing Reg models remain tools and
frozen research outputs. No NEW Reg experiment/architecture/seed sweep under
this stage. Existing authorized3.60Mrun remains separatelytracked; user has not
explicitly cancelled it. Do not assume GPU0free or start parallelGPUtraining.
Alreadyimplemented envfoundation in src/minimol/environments: reset/step,
budgets, public/privateoutcomes, HTTP/Gym/TRLenvironmentadapter.32realtrain
smokeepisodes/128queries, not trainedpolicyquality. TRLinstalled0.27.2 still;
GRPOend-to-end unready, do not silently mutate frozenmain dependencies.
NEXT CPU: molecular objective/range+splitidentity/scaffold audit; first common
policy evaluator on measured Mol-Select and Bio-Edit. Then supervisedCPUranker
and acquisitionbaseline, only after that a boundedtoolLLMpilot in isolatedenv.
No automatic22endpointtraining/RL/syntheticrewardclaim/RetroRanktraining without
verifier. Lipophilicity maximization alone is NOT useful drugoptimization.
Evaluation heldout labels host-only, no trainingupdates; biological/scaffold
group metrics and pairedquery budgets. No newdata/GPUallocation/publication
in this planning turn. Old Reg-specificpriority notes below are historical.
<!-- END_PLATFORM_ENV_PRIORITY_30NOV -->

<!-- OWN_SIZE_CONTROL_V1_RUNNING -->
30Nov CURRENT JOB: artifacts/reg_size_control_v1, single own3,602,819parameter
encoder recipeconstruct_4m. User explicitly approves full size experiment.
Script scripts/run_reg_size_control_v1.py, config samebasenameJSON, protocol
docs/Reg_Size_Control_Protocol.md. Source/runtime/trainer/tests frozen atlaunch.
Detached coordinatorPID258166, workerPID258519 initially; confirm liveness in
GPUenvironment ps/fuser, not sandbox PIDnamespace. Launcher
artifacts/reg_size_control_launch_v1/{launcher.json,coordinator.log}.
DO NOT launch duplicate/concurrentGPU0work; no GPU1. Check admission/progress/
execution/status.json before reporting or resuming. ActualtimingprofileB512
~.182808s/update,2801ex/s,peak11395322880bytes,positiveactualstemgradient.
ADMISSION PASS: full60cost27653.489432751s(~7h41withmargin), no horizoncut,
within35952.4999723sremainingstagecap. Actualtrainingcheckpoint200updates/
102400presentations saved, optimizerstate present and stemSHAchanged. GPU0
observed97%,12032MiB actual. Allinputhashesverified. Audit
artifacts/reg_size_control_review_v1/running_snapshot.json.
Fresh RANDOMweight nativeFP32inference timing~2984ex/s/B128/2RCviews;
timing-only estimate, NOT trainedquality/speedconfirmation. Fullval20.10s.
No qualityclaim before fullytrained. InitialGPUprofile only disposableweights.
Scientificcontrol completed full6001.884Mseed29, sameB512/LR.0006/rawL1/
BF16train/FP32eval/TF32off/EMA/active932106presentations of627661uniquerows.
Only sizevariant changes widths/expansion/projection, not newblockfamily.
Different shapes => matchedseed, NOT identicalweights; no importedlearnedtensors.
Only fixed reporterflanksdecoded. Never resume historicalseed11oneepoch3.60M.
Fullmax60/min16/patience12 same dualimprovementstopping; compactfixedcompanion
kept ONLY for matched stopping. Diagnostic5.656359Mpair is NOT product/win.
Primaryproduct ONLY standaloneexpert.pt,3.602819M/2RCviews, selectedbyvalMAE.
Must beat newownpairval.370626467/.565278646 by original.25%MAE/.5%RMSEgates
withcell/stratumguards. Report against1.884Mcontroltoo; passingdiagnosticpair
gates does not promote standalone. No teacher-targets/newtest/automaticfollowon.
Full60costadmission with30%margin+120s,22GiBmemorycap; hardcap36000s(10h)
from originalremaining37685.766875585s, no newallocation/reset. NOT_ADMITTED
if fullhorizon does not fit, no hiddenbatch/horizonchange. Exactreplay every100
updates; explicitresume sameidentity/cumulativebudget only. No autopublication.
10relevantCPUtests/RuffPASS. ASTaudit verifies loss/step/profile/admit and
entirefitloopbeforeexportmetadata identical to successfulsmallertrainer.
Mainwinner ownpair and oldStandard/Compact/checkpoints remain preserved.
Older no-activejob/status notes below superseded by this currentblock.
<!-- END_OWN_SIZE_CONTROL_V1_RUNNING -->

<!-- OWN_PAIR_FINAL_30NOV -->
CURRENT FINAL 30Nov: all authorized stages COMPLETE, no active ownGPU jobs or
queuedfollowon. New ownpair fixedbenchmark retained as named researchmodel:
configs/models/reg_context_pair_benchmarked_v1.json, documentation
docs/Reg_OwnPair_3_938M_Result.md. Singlefile checkpoint benchmarkstage/model.pt
SHAdecd0a3e3354a175cad4287442d2926b925c8c508dc2fd4180b744eb0bb17c93;
load_context_pair/predict_reg_context_pair.py, no sourcefiles needed.
NewpointbesttestMAE.339530515 vs old.340570524 and Mal.345438725(-1.71035%).
RMSE.520588854 improves old.523754877 but remains worse thanMal.518728371.
No universalwin/independentconfirmation; vsoldMAE CIincludes0. Alloldmodel
files and primaryaliases preserved.3.937767M/3ownencoders/5views, not singleCNN.
Own-onlyproduct, compactlegacytransfer+newcleanscratch expert disclosed.
Fresh FP32test/reference parity0, nativeexport/fullvalparity0; receipts verified.
Runtime batchingstage COMPLETED NO_RUNTIME_PROMOTION:1.01866xspeedup(<1.05gate),
maxFP32delta9.54e-7, roughly doubled CUDAallocation. Do not select optional
fastvariant by default. Originalqualityruntime retained, ~11.66xslower thanMal.
Fastcheckactual19.089606416s chargedonce, originalremaining37685.766875585s;
finalaudit artifacts/reg_context_pair_review_v1/final_state.json. No reset,
newallocation/GPU1/publication/newtestfit. Model/data artifacts remain LOCAL_USE.
Futurework: profile real compute bottlenecks or develop singleownnetwork from
measuredtrain/declaredownteachers; predeclare train/valprotocol. Do not tune
under new test-stratum findings, repeatfailedLR/headfamily or launch unbounded
sweeps. Existingbenchmark remains a reusedpublictest, need independentassay.
Older RUNNING/QUEUED notes below are historical and superseded by this block.
<!-- END_OWN_PAIR_FINAL_30NOV -->

<!-- OWN_CONTEXT_PAIR_FIXED_TEST_COMPLETE_V1 -->
30Nov CURRENT RESULT: fixed public benchmark COMPLETED and ALLparent/nested
hashes VERIFIED. OwnPair3.937767M testMAE.339530515 vs Malinois.345438725
(-1.71035%) and retainedStandard.340570524(-.30537%). All3cellMAE and Spearman
better vsMalinois; NOT universalwin: RMSE.520588854 vsMal.518728371(+.35866%),
Pearson/choice/regret remain weaker. VsownStandard RMSEimproves.60449%.
Pair-vsMalMAEdifference locusCI95[-.008939600,-.002786498]; vsStandard
[-.002226963,.000118736] includes0. Reusedpublictest/adaptivehistory =>
descriptive evidence, no independentconfirmation or guaranteedimprovement.
Source artifacts/reg_context_pair_benchmark_v1/report.json and
artifacts/reg_context_pair_review_v1/verified_summary.json. Known62582cohort,
freshstrictFP32Malinois matches priorcache EXACT0; export/fullvalparityEXACT0.
OwnPair singlefilemodel.pt +manifest.json in benchmarkstage; runtime
reg_context_pair_runtime/predict_reg_context_pair.py. Source weights preserved;
no publishednetwork in product. Newpair has compact's TWOencoders plusonefresh
expert:3ownencoders/5logicalviews, not singleCNN. Fresh1.884227Mexpert is scratch;
compact2.053540M legacytransfer retained. Not claim entirenewpaircleanscratch.
CPUAPI/CLI3nativeDNAlength5/73/200 PASS exactdelta0 with externalflankaccess
forbidden, artifacts/reg_context_pair_api_check_v1/verified.json.
GPUbatch128throughput: ownpair1839ex/s, oldStandard2822, Mal21450; pair~11.66x
SLOWER thanMal despite4.12%fewerparams; disclose, not fastcompactwin.
Benchmark134.749149777s chargedonce =>originalremaining37704.856482001s.
NOW inference-only speedcheck artifacts/reg_context_pair_fast_v1 onGPU0,
no training/newtest. Batches bothRCviews through eachownconstruct once,
3branchcalls vs5 but same5logicalviews, no parameter/meanweight changes.
Source checkpoint unchanged. FP32numericalparity validationnative~2048rows
atB1/128/256, tolerance1e-5max/1e-6mean; 3alternatingtimingsessions.
Require>=1.05xspeedup+allparitychecks before optionalruntimepromotion; otherwise
NO_RUNTIME_PROMOTION and retainoriginalruntime. Cap300s fromexistingremaining.
Scripts/check_reg_context_pair_fast_v1.py; reg_context_pair_fast_runtime.py;
4relevantCPUtests/RuffPASS. Do not edit frozen fastchecksource/tests while run.
No nexttraining/sweep/publication or repeatedtest; preserved models untouched.
Check currentfaststage status, verify receipts/chargeactual once oncompletion.
<!-- END_OWN_CONTEXT_PAIR_FIXED_TEST_COMPLETE_V1 -->

<!-- OWN_CONTEXT_PAIR_BENCHMARK_V1 -->
30Nov CURRENT: full600 context run COMPLETED with actual own-only qualitywin.
artifacts/reg_context_control_v1:37epochs/fixedpatience12, bestexpert/pairE25,
MAEexpert.388672695; pair.370626467/RMSE.565278646 vs ownStandard
.374859835/.572731395 =>1.1293%MAE/1.3013%RMSEgain, ALLcell/strataguardsPASS.
Full37epochs/67377updates; actual8192.959400078s under18000cap.
LRcontrol completed36epNO_GO,4475.617605366s; queue FINISHED, no nexttrain.
Ownpair3.937767M/5views =compact2.053540M + fresh600expert1.884227M,
fixed.5/.5, no Malinoiscomponent/targets. Compact legacytransfer disclosed.
PrimaryStandard/Compact files remain immutable. No scratch architecture sweep.
NOW fixed benchmark artifacts/reg_context_pair_benchmark_v1 started GPU0.
Check execution/status.json and progress.json before doing anything else;
do not duplicate benchmark or launch concurrentGPU0work. Script
scripts/benchmark_reg_context_pair_v1.py; protocol
docs/Reg_Context_Pair_Benchmark_Protocol.md.900s cap from originalremaining
37839.605631778s after prioractualcharge; no newallocation. GPU1 not used.
Freeze selectedpair before opening knownpublictest62582rows. Compare ownpair,
retainedStandard and publishedMalinois, all strictFP32/TF32off/GPU0. Fresh
Malinois is EVALUATION ONLY, must match prior strictcache<=1e-4max.
No testfit/alpha/epoch choice or follow-ontraining. Reusedpublictest explicitly
not independentreleaseholdout. Allregression/events/cells/strata/choice metrics
and descriptive pairedlocus intervals, residentGPUtimingallviews recorded.
Singlefile ownpair exportmodel.pt +manifest.json stored inside benchmarkstage;
loader src/minimol/reg_context_pair_runtime.py, CLIpredict_reg_context_pair.py.
Runtime includes two own graphpayloads, no originalsourcecheckpoint/flankfiles
needed. Native128mixedlength/fullval parity verified before test inference.
Nine relevantCPUtests/RuffPASS. Source/config/protocol/runtime/tests frozen
once benchmarkstarts. No publication/upload/primaryaliasreplacement.
On completion verify parent+stage+ALLnestedoutputhashes and chargeactual once;
report testoutcome honestly even if validationwin fails to transfer.
<!-- END_OWN_CONTEXT_PAIR_BENCHMARK_V1 -->

<!-- OWN_BRANCH_DIAG_AND_CONTEXT_QUEUE_V1 -->
CURRENT: LR control still running; ONE context-only follow-on QUEUED, not yet
training. Queue artifacts/reg_context_control_queue_v1/status.json;
launchPID561426; check in GPUenvironment ps, not sandbox PIDvisibility.
Do not run any duplicate/concurrentGPU0job. Check queue and LRstage beforework.
CPU validation-only diagnosis COMPLETED artifacts/reg_own_branch_errors_v1/report.json;
allinputhashes verified, no fitting/test/GPU. OwnConstructMAE.38690836,
ownExpanded.40056531, cachedmean.37486284. Residualcorr.8126/.8216/.8364;
top1%rows cause21.89%total squared error. ModerateMAE.35738417 vs published
.34744702; strongConstruct.755599 vs Expanded.842948, weakExpanded.247541
vs Construct.253138. Branches complementary; no evidence for replacing winner
with recent weaker scratch encoder. Label-selected roworacle.32189 is NOT
deployable/gate and no fitting occurred. Expandedcache lacks sequencehash;
labels/locusordering+composition consistency checked. Cachedmean differs from
nativeStandardmeanabs.00010060/max.00142467 (historical backendsettings),
so this is attribution not exactserving parity or newqualitywin.
Next ONE controlled context contrast: scripts/run_reg_context_control_v1.py,
configs/evaluation/reg_context_control_v1.json, protocol
docs/Reg_Context_Control_Protocol.md. Scientificcontrol originalcompleted
reg_independent_window_v1 (LR.0006/window320), candidatewindow600 ONLY,
same seed29/B512/LR.0006/data/AMP/EMA/optimizer/selection/stopping.
Budgetparent is LRcontrol, NOT scientificcontrol. Wait for completed LRreceipt;
subtract itsactualelapsed+CPUdiagnosistime once. Cap18000s/5h, full60horizon
costadmission required, no horizoncut/newallocation/GPU1. Fixedownpair3.937767M
and samepromotiongates vs Standard. Initialstemidentity must match control.
Queuedsourcehashes frozen, changedsource or parentfailure BLOCKS; no retry,
no further automaticseed/arch experiments/notifications/publication/test.
Queue waits15s polling/max12600s with no GPUusage, then executes one stage.
13relevantCPUtestsPASS/RuffPASS; new test proves window600/originalConstruct
exactforward equivalence with sharedweights. Queuecode/model/protocol frozen
once queued. Preserve currentStandard/Compact and all completed artifacts.
<!-- END_OWN_BRANCH_DIAG_AND_CONTEXT_QUEUE_V1 -->

<!-- OWN_WINDOW_LR_CONTROL_V1 -->
CURRENT NEW EXPERIMENT: artifacts/reg_window_lr_control_v1, supersedes older
completed/running notes below. Authorized paired LR-only scratch comparison:
maximumLR0.0003 vs completedwindowLR0.0006; seed29/window320/batch512,
data/precision/optimizer/EMA/selection/stoppingpolicy unchanged. Frozen reused
trainer reg_independent_window.py. Scientific config guard rejects confounds;
initialstem SHA must match control. New profile ONLY512 to pin batch.
Script scripts/run_reg_window_lr_control_v1.py; protocol
docs/Reg_Window_LR_Control_Protocol.md; config samebasename JSON.
Detached coordinator launch PID476326; check GPUenvironment ps/fuser and
execution/status.json, not sandbox PIDvisibility. Launcher
artifacts/reg_window_lr_control_launch_v1/{launcher.json,coordinator.log}.
DO NOT start duplicate/concurrentGPU0work. New source/config/tests frozen
once launch begins; preserve original windowcontrol artifacts/receipts.
Stagecap10800s from remainingoriginal50508.339673652s, no newallocation.
Profile must admit full60/min16/patience12 horizon; no automaticepochcut.
Same fixedownpair/gates, no alpha search/test/publication/primaryreplacement.
Compare shared-epoch trajectories and selected outcomes vs windowcontrol;
different stoppingepochs possible under identicalpatiencepolicy. Beating
windowcontrol alone does not pass promotion vs retainedownStandard.
Nine relevant CPUtests and RuffPASS. Check admission/progress before reporting
actualtraining or quality. No automatic furtherseed/arch experiment.
ADMISSION VERIFIED PASS: B512/full60 estimate10238.309599521s withmargin,
no horizoncut, allinputhashes and identicalinitialstem verified; actual200steps
/102400presentations saved. GPU0observed96%, coordinator/workerconfirmedalive.
Audit artifacts/reg_window_lr_control_review_v1/admission_verified.json.
<!-- END_OWN_WINDOW_LR_CONTROL_V1 -->

<!-- OWN_INDEPENDENT_WINDOW_COMPLETED_V1 -->
CURRENT: window320 stage COMPLETED_EXPERT_NO_PAIR_PROMOTION, no activejob.
Supersedes RUNNING block below. Completed43epochs/78303updates/40080558
presentations, fixedpatience12 after bestpairE31; beststandaloneE19.
Ownscratch1.884227M validationMAE.398532980/RMSE.600538263.
Fixedownpair3.937767M validationMAE.374878573/RMSE.570699201 versus
retainedownStandard.374859835/.572731395. MAE essentially tied/slightlyworse;
RMSE improves~.355%, below predeclared.5%gate. MAE/RMSEgatesFAIL,
cells/strataguardsPASS. No pairpromotion/sourcechange/testinference.
Whole stage5080.559250669s(~84.7min); charged once against55588.898924321s
remainingbeforestage =>50508.339673652s originalremaining, no newallocation.
Parentreceipts and ALL nestedoutputhashes verified. Native reload maxdelta0.
Audit artifacts/reg_independent_window_review_v1/completed_summary.json;
report artifacts/reg_independent_window_v1/report.json. Keep files frozen.
Do not infer crop or batch caused qualityloss: window/seed/LR/AMP/batch differ
from prior successful recipe. No automatic newtraining or test afterthisrun.
<!-- END_OWN_INDEPENDENT_WINDOW_COMPLETED_V1 -->

<!-- OWN_INDEPENDENT_WINDOW_RUNNING_V1 -->
29Nov CURRENT ACTIVE JOB: artifacts/reg_independent_window_v1. Check its
execution/status.json, progress.json and execution/jobs output before doing
anything else. Detached coordinator PID305731, worker PID305837 at launch;
verify PID identity/liveness rather than assuming numbers still belong to it.
Launcher artifacts/reg_independent_window_launch_v1/launcher.json and
coordinator.log. DO NOT launch duplicate training or concurrent GPU work.
IMPORTANT: sandbox ps/os.kill cannot see GPU process namespace. An initial
sandbox liveness check falsely suggested exit; escalated ps/fuser confirmed
both original processes alive. One attempted --resume was rejected by flock,
no duplicateworker or interruption. Check liveness in GPU executionenvironment.
This is authorized own fresh scratch encoder seed29,1,884,227params,320bp
central window of600bp assay construct, all1..200bp variableDNA retained.
No learned weights copied, no foreign targets/network, no test labels.
Only fixed nonlearned reporter flank buffers decoded from own checkpoint.
Window metadata required in serving; use reg_independent_window_runtime.
First full600profile NOT_ADMITTED16704.09s; no full600training occurred.
Window full60epoch horizon ADMITTED9007.98s including margin, no horizoncut.
Max60/min16/patience12 in BOTH standalone and fixedpair improvement, rawL1,
EMA,BF16train/FP32eval,627661unique/932106presentations per epoch.
Measured throughput B2568019/B5128651/B10248812/B15368871ex/s; chooseB512
as smallest within5%peak, not maximalmemorybatch. GPU0 observed95%util,
4449MiB; GPU1 idle. Actualstudentstemweights changed, optimizerstate exists;
firstepoch completed. Early metrics NOT a finalquality result.
Audit artifacts/reg_independent_window_review_v1/running_snapshot.json.
Fixed own-onlypair .5compact2.053540M+.5fresh1.884227M=3.937767M/5views.
Pair retains compact legacytransfer; only newexpert is cleanscratch.
Validate fixedgates vs ownStandardMAE.374859835/RMSE.572731395 beforetest.
No alias/source replacement or testaccess in this running stage. Completion
exports expert.pt/pair_expert.pt and report automatically, checks native reload.
No automatic extra experiment, architecture sweep or publication after it.
Window stagecap10777.433434485s; priorfull600profile22.566565515s charged
within original cumulative10800s. Remainingoriginal beforewindow55588.898924321s,
not new allocation. On exit charge ACTUAL elapsed once, verify all receipts.
Do not edit frozen running source/config/protocol/tests; changes invalidate
receipts. Resume only sameidentity/exactcheckpoint/cumulativebudget if needed.
Protocol docs/Reg_Independent_Window_Protocol.md. Seven new CPUtests/RuffPASS.
Older completed statuses below are history, not current activejob status.
<!-- END_OWN_INDEPENDENT_WINDOW_RUNNING_V1 -->

<!-- OWN_JOINT_RUNNING_V2 -->
29Nov OWN MODEL WORK COMPLETE/VERIFIED, NO NEW QUALITY WIN.
Primaryproduct ONLY own2.05354M and own3.703733M, modelcards docs/OWN_MODELS.md,
catalog configs/models/reg_own_priority_v1.json. Standard nowonefile checkpoint
 artifacts/reg_own_standard_export_v1/model.pt SHA6bc88d8c0fd0cd7799a02964337a406be8bafd9876f98db969249b5b12012ad0;
loader reg_own_standard_runtime/predict_reg_own.py, exactCPUAPI+CLI3DNAparity,
EQUIVALENT export notnewquality. No originalcomponent/teacher/flanks needed.
Compactce097f1c…unchanged. Legacytransferdisclosed, no cleanscratch claim.
Fullownjoint3.730712M bothencoders REALLYtrained627661x2=1255322presentations,
2454updates/B512, trueL1+.25MSE/no foreignteachercomponent/targets. Bothstem
positivegradients+actualweightchanges, FP32reloadmax4.768e-7,buffersunchanged.
E1VAL.377025262/.574270689;E2.377770062/.574570663 vsownsource.374859835/.572731397.
BothepochsallqualitygatesFAIL,NO_GO,selectedNone,FAILED_FINAL_EMAexportonly.
No newtest/source replacement. See docs/Reg_Own_Joint_Result.md.
Preliminaryv1 stopped due faulty ZERO-HEAD artificialtestfixture; source model
mathunchanged. Originalfixture preservedsnapshot+review, DO NOTresumev1. v2
validatesoriginalinputhashesviasnapshot and coreAST/configSHA equivalence,
resumesexactoldoptimizer/model/RNG/loaderwithsameidentity,no lostupdates/reset.
Charged67.303728579s + v2738.805682985s = 806.109411564s within1800cumulativecap.
Remainingoriginal55611.465489836s, no newallocation/GPU1/activejobs/followon.
4newCPUtests/RuffPASS; jointCLI3DNAsoftwarePASS. Currentparent/nestedhashesverified.
Currentpost docs/posts/2026-11-29-minimol-own-models.ru.md; old7.81Mforeign
mixturepost/figure archived, not a claim about own-model superiority.
Next: stop these failed frozenhead/joint-finetune sweeps. New independent own
<=1.884Mexpert with seed29 using successful own2Mrecipe/fullhorizon+profile;
no distilling same source or published model. Fixed own-only qualitypair
compact2.05354+expert<=1.884227 => <=3.937767M, no competitor graph. This is a
hypothesis, not guarantee; predeclare horizon/cap/weights and validate beforetest.
Audit train/validation bias+source groups, independentassay before releaseclaim.
No weights/data/post upload, commit or publication. Artifacts ignoredLOCAL_USE.
<!-- END_OWN_JOINT_RUNNING_V2 -->


<!-- OWN_MODEL_PRIORITY_V1 -->
29Nov USER CORRECTION: OWN MODELS ARE PRIMARY; NO MALINOIS COMPONENT/TARGETS.
Currentcatalog configs/models/reg_own_priority_v1.json. Keep own2.05354M and
own3.703733M;7.81Mforeign-containing mixture is archived comparison ONLY,
not our own-model or compact-model victory. New own training must not start
from rejected dual-teacher checkpoints. Preserve/disclose legacy transfer;
no clean from-scratch claim. Currentpost docs/posts/2026-11-29-minimol-own-models.ru.md;
posts/README.md archives oldmixturepost/evidence; originalfiles/hashespreserved.
OWN cross-feature architecture implemented/fullytrained: artifacts/reg_own_fusion_v1,
3730712params,26979trainablehead,full627661x20=12553220presentations/780updates,
batch16384, true experimentalL1+.25MSE+.05residual, no foreign network/targets.
Own frozenbackbones pass latentfeatures into learned cross-interaction layer;
this run did NOT train encoders. Allvalidationepochs5/10/15/20 fail MAE/RMSE
quality gates. SourceVAL.374859835/.572731397, final.376882184/.573600713.
NO_GO_RESEARCH, selectedepochNone, FAILED_FINAL_CANDIDATE export only;
no source/primary changes, no newtest or automaticfollowon.
Docs docs/Reg_Own_Fusion_Result.md and docs/Reg_Own_Fusion_Protocol.md.
3newCPUtests/RuffPASS; cached/native max7.153e-7, reload0, frozenbaseBYTEUNCHANGED;
singlefile inference needs no originalcomponent/teacher/flanks files; CLI3DNAPASS.
Allparent/stage/nestedhashesverified; actualGPU0231.244412979s/cap600;
remainingoriginal56417.574901400s; nonewallocation/reset/GPU1/activejobs/publication.
Next: stop frozen-head sweeps; one jointly trained own-encoder candidate on
true fulltrain labels under~4Mbudget, remove explicit no_grad in training
wrapper and prove bothstemgradients, no stalefeaturecache, profile/admit fixed
horizon before training. Only after own improvement develop2M viaownteachers.
Externalpublished models allowed for EVALUATION only, not inference product.
<!-- END_OWN_MODEL_PRIORITY_V1 -->


<!-- REG_DUAL_FULL_V1_STATUS -->
29Nov FULL-TRAIN + FIXED MIXTURE TEST COMPLETED/VERIFIED; POST DRAFT READY.
See docs/Reg_Dual_Full_Result.md, artifacts/reg_dual_research_delivery_v1/verified_summary.json.
Fullstudent BOTHencoders/all2053540params actuallytrained627661x2=1255322
presentations/2454updates, train512/inference1024, BF16train/strictFP32eval,
source ce097f1c… BYTEUNCHANGED. FinalVALMAE.378498026/RMSE.576878032 vs
source.377174765/.576171171: NO_GO_RESEARCH, no source/primary replacement.
Bothstemgradientsfinite/nonzero and bothstemweightschanged; buffersunchanged,
reloadmax7.153e-7. No frozenfeaturecache/subset-full-epoch confusion.
FAILEDstudent NOTinferredontest, eligibilitypolicydeclaredbeforeoutcomes.
Retained mixture config configs/models/reg_dual_benchmarked_v1.json;
7810916params/5views, fixed own+publishedMalinois50/50, includesMalinoisitself.
FRESH PUBLIC TEST62582: MAE.329076298 vsMal.345438725 (-4.736709%);
RMSE.500392482 vs.518728371 (-3.534777%). Pearson/Spearman/allcellMAE+RMSE/
all3strataMAE/cellchoice/Brier/NLL/ECE/all12AUROC+12AUPRC better.
Absolute cellwise bias WORSEall3: do not claim every statistic or universal win.
LocusMAE CI95[-.017962274,-.014788528], descriptive after adaptive publictest
reuse, NOTindependentholdout/SOTA/release proof. No alpha/weight/test tuning.
Runtime src/minimol/reg_dual_runtime.py, scripts/predict_reg_dual.py;
docs/Reg_Dual_Runtime.md; CLI3mixedlengthDNA PASS;26CPUtests/Ruff PASS.
Post docs/posts/2026-11-29-minimol-research-update.ru.md; PNG/SVG+sources in
 docs/posts/assets; generator scripts/render_reg_research_post.py, visualQA PASS.
Stagesactual962.984836109+36.914744511=999.899580620s;
remainingoriginal56648.819314379s; nonewallocation/reset/GPU1/activejobs/followon.
Allparent/stage/nestedhashes verified. LOCAL_USEweights/data/cachesignored;
postfigureonlyderivedmetrics. No commit/upload/publication performed.
Next: independentcompatibleassay, measuredlatency, objective-alignment diagnosis;
do not blindly continue MSE-only KD or select architecture/offsets on publictest.
<!-- END_REG_DUAL_FULL_V1_STATUS -->


27Nov DUAL-TEACHER SERIES COMPLETED: ALL THREE NO_GO_RESEARCH.
See docs/Reg_Dual_Teacher_Series_Result.md and
artifacts/reg_dual_teacher_series_v1/verified_summary.json. Same2053540params,
source EncoderMix20 ce097f1c… BYTEUNCHANGED (valMAE.377174765/RMSE.576171171).
2-affine MAE.379219357/RMSE.579225182; fulltail.379708872/.579619901;
joint construct-readout+tail.379745161/.578691375. All truequality gatesFAIL;
no primary replacement or newtest score. Trainable21456/552299/755758.
Fixed own+publishedMalinois50/50 teacher has VAL .360920732/.545362826,
BUT7810916params/5views/Malinois-derived; not a compact-model win.
Teacher MSE decreases ontrainprobe ANDval yet true MAE/RMSE worsen;
moderate improves, weak+strong regress. Do not continue this partial-adaptation
recipe blindly or infer architecture cannot work. Each32768train+2048probe,
16subsetpasses, NOT16fullepochs627661. No labelgradients/test parsing/inference.
All receipts/nestedhashes/fullDNAcacheparity/frozenstate/20CPUtests/Ruff PASS.
GPU0 only; cumulative actual489.921059094s; remaining
original57648.718894999s; no reset/newallocation.
No ongoingjobs/automaticfollowon. Weights/arrays ignored LOCAL_USE; no publication.
Next specified in result doc (NOTimplemented/started): full-train teacher targets
plus actual end-to-end encoder gradients, no invalid reuse of frozen-prefix
feature caches; profile and fix full horizon/cap before admission, same quality
gates and preserved epoch0. Do not tune models on already reused publictest.


27Nov USER-AUTHORIZED FIXED TEST BENCHMARK COMPLETED/VERIFIED.
See docs/Reg_EncoderMix20_Benchmark_Result.md and
artifacts/reg_encoder_mix20_benchmark_v1/report.json. EncoderMix20 2053540params
vs published Malinois4107183: same62582testrows MAE.3435240524 vs.3454387254,
0.5543% numerical improvement, all3cellMAEs better. Locus CI95 delta
[-.005194754,+.001310924] crosses0: no statistically clear superiority.
RMSE/Pearson/moderate+strong activity/cell choice/Brier/NLL worse;
Spearman effectively equal. Val58811 MAE.3771747651 vs.3818261941.
Fresh both FP32 TF32off, no training/selection/test calibration. Publictest
already reused, not independent release evidence. No promotion/publication.
Actual58.639559012s/cap600 existing allocation; remaining58138.639954093s.
Parent/stage/nested outputs verified; 11CPUtests PASS and launcher Ruff PASS.
Next: train-only diagnostics for moderate/strong errors and compression;
no tuning on test, independent compatible holdout before superiority release.


27Nov FOLD+ENCODER CONTINUATION COMPLETED/VERIFIED. Newresult
 docs/Reg_Folding_and_Encoder_Result.md. TwoGPU0stages106.714273878+148.924634188=
255.638908066s active, caps360each, NONEWallocation/reset/GPU1/test/followon.
Remainingoriginal58197.279513105s. Alloldreferences retained.
Fold-only rank64:2043172params (8384less/21affineBNpairs), full58811strictFP32
source/foldparity max2.861e-6/mean1.626e-7/MAEdelta-2.95e-9. Equivalentfunction,
NOTnewlearnedquality. ResidentGPUFP32timing1/128 speedup1.110x/1.084x;
NOTencoding/servingtiming, NOTmeasuredformix20. Manifest
configs/models/reg_lowrank_folded_reference_v1.json, checkpointfold_v1/folded_only.pt.
Rank68candidate2052900MAE.377461087 vsparentstrict.377478411, parentCIincludes0,
NO_GO_RESEARCH. Source/primary437872df… untouched. Donotkeepgrowingprojection.

ONEadaptivemidencoderfallback actuallytrained: configreg_lowrank_branch_v1,
sourcefoldedrank64, blockexpanded.primary.encoder.blocks.4.mix8→20, new10368DOF,
alloldusedweightstensorsBYTEUNCHANGED, projection64unchanged. Total2053540<=2053591.
32768TRAINx16cachedpasses/1024updates/512, ownteacherMSE/no experimentalgradient,
source/probe2048 selectiononlyTRAIN inclzero-outputinit. Cache~12.03GBRAMONLY,
fullremainingencoder+pool/headsrecomputed, notjustnewhead. Initialzero/cacheparity0;
finalreloadedcachevsrealDNAmaxdelta1.907e-6. ProbeMSE.00595524→.00567820/E16.
VAL58811MAE.377174765 vsparent.377478408 (.08044%gain), primary.378018638(.22324%).
RMSE.57617117, all3cellMAElower(.38395863/.34879825/.39876742), moderate/strongbetter,
weakslightlyworsebutwithin.5%. ParentguardsPASS; sourceCI[-.00055672,-.00008989],
primaryCI[-.00146767,-.00034102]. Bothincremental/cumulative .25%thresholdsSTILLFAIL:
NO_GO_RESEARCH, no primarypromotion/thresholdrelaxation. MalMAE.381824214:
pointgain1.2177%, all3cellMAElower, CI[-.00822964,-.00138157]DESCRIPTIVE notunseenholdout.
Moderate/RMSE/Pearson/Spearman stillloseMal, legacystrong.75302644betterthannew.76030610.
Newexploratorymanifest configs/models/reg_lowrank_branch_research_v1.json;
checkpointartifacts/reg_lowrank_branch_v1/candidate.pt SHA
ce097f1c9be009fc109e1a296c1810236200503ef4f284a92995f384d6010cb3.
Bothfoldedreference/newcandidate standalone load_folded+predict_reg_folded CLI3DNA
smokePASS, no teacherweightsneededforinference. CLIforcescudnn/matmulTF32OFF to match
validatedscope; Pythonloaderdoesnotmutatebackendflags. Allreceipts/nestedhashesverified,
11newCPUtests/RuffPASS. Artifacts/weightsignored/LOCAL_USE, no data/code imports/
Gitcommit/publication. No ongoingjobs. Keepoldprimaryandanchor untouched.
NextRESEARCHOPTION(notimplemented/trained): samebudget mix8→16(6912)+output8→16(3456)
vs currentmix20/output8. Needsamefoldedsource/data/updates/seed andindependentconfirmation;
freezeonce+maskBOTHlayerpairs, not2single-layercallswhichdisablefirstpair. STOPcurrent
requesthere, noautomaticranksweep orblindmoreepochsof failedmeasuredrecipe.


27Nov FOLD COMPLETED + ONE ENCODER FALLBACK RUNNING. Foldstage106.714273878s,
NO_GO_RESEARCH forrank68:MAE.37746109 vsparentstrict.37747841, CIincludes0;
neverpromoted. Fold-onlyFULL58811parityPASS max2.861e-6/mean1.626e-7/MAEdelta-2.95e-9,
21pairs/8384paramsremoved→2043172. Same strictFP32 residentGPUtiming1/128:
1.110x/1.084x. Equivalentresearchmanifestconfigs/models/reg_lowrank_folded_reference_v1,
sourcequalitystillparentEXPLORATORYNOTpromoted; frozenprimaryv2unchanged.
Foldreport/nestedhashesverified; originalremaining58346.204147293s.

AdaptiveONE encoderfallback afterprojectionNO_GO, announceduserbeforelaunch:
configreg_lowrank_branch_v1/docs/Reg_Lowrank_Branch_Protocol.md,
src/minimol/training/lowrank_branch_fit.py/scripts/run_reg_lowrank_branch.py,
rootartifacts/reg_lowrank_branch_v1/session32552. Expandmidmultiscalemix
expanded.primary.encoder.blocks.4.mix rank8→20, new10368DOF, alloldweightslocked,
sourcefold-onlyprojectionrank64unchanged. Total2053540<=2053591. Newrightownteacher
residual+newleft0. 3CPUtests/RuffPASS actualcache/remainingencoder/masks/gradfreeze/
isolatedold-loopnamespace/admission. Data32768train+2048probe, RAMonlyFP32skip+
mixinputs/valid/constructmean~12.03GB, NOdiskcache/experimentalgradient/newdata/test.
Realzero-output andcachedparityEXACT0 on2048TRAINprobe. AdmissionPASS batch512,
meanupdate.08738s, peak15.520GB,1024updates(all16calibpasses)projected206.32s vs
312.63remaining, no horizoncut. SameoldfixedownensembleMSE/Adam3e-4/WD0/cosine/clip1,
TRAINprobeselectioninclinit; thenfullvalidation58811/reload. FP32TF32OFF both.
Sameincremental/cumulativeprimarygates asfrozenfoldprotocol, legacyseparate.
One360sGPU0oldallocationcap,newhours0/noreset/followon. Awaitreport/pollactualsession.
STOPafterthisboundedtrial ifno usefulgain; retainfoldedversion, nofurther ranksweep.


27Nov NEWUSER FOLD+RANK68 RUNNING: sourceexploratoryRank64/2051556/MAE.377478284
SHA49eee84e…cf684bd (NOTpromoted); primaryresearch437872df…/MAE.378018638 unchanged.
New source/models/lowrank_bn_fold.py, reg_folded_runtime.py, scripts/run_reg_lowrank_fold.py,
configs/evaluation/reg_lowrank_fold_v1.json/docs/Reg_Lowrank_Folding_Protocol.md.
8CPUtests/RuffPASS: affine/depthwise/pointwise foldoutputs+inputgrad/no mutation,
eval/statreject,cap, fullreal-family fold→grow→cachefit→standaloneload,
SHA-before-load, cumulative/incrementalgates/orderchecks. Newfilesfrozen atlaunch.
21constructBNpairs save8384params, folded-onlyrank64=2043172. Fold+4rank9728DOF
→2052900<=2053591 (1344morethanrank64parent, samehalfMalcap). Initialeffective64/
capacity68/leftnew0, oldfactorscopied; onlynew4directions train afterfolding,
oldfoldedweightslocked. StrictFP32cudnn/matmulTF32OFF forBOTHfreshsource andfolded.
Firstfull58811source/foldparity max<1e-4/mean<1e-5/MAEdrift<1e-6, fail=>NOFIT.
Then32768TRAINx16/512cachedupdates/1024/ownteacherMSE/trainprobe2048selection,
no test/newdata/encoderupdates. Distinctincremental>=.25%vsparent and cumulative
>=.25%vsFIXEDprimary +negativeCI/nonregparent. Neitherloosensprimarybar orlegacyguard.
One360sGPU0cap inoldremaining58452.918421171s,newallocation0/noreset/followon.
Rootartifacts/reg_lowrank_fold_v1/session91467; poll actualsession for liveness.
Awaitparity/admission/fullreport. Keepalloldmodels/protocols/inputs untouched.


27Nov MAXCONTINUATION FINISHED/VERIFIED, supersedesrunning/recovery below.
Result docs/Reg_Lowrank_Measured_and_Growth_Result.md. Measured v1 NO_ADMISSION,
profile11.975596507s charged; v2 SINGLEbalanced completedFULL2epochs/1255322
presentations/2454updates afterSIGTERM+exactresume1000. Active947.509057341s incl
422.692408872failedattempt; total959.484653848s/cap1500, nonewallocation/reset.
E1MAE.37843085/E2.37872720 vssource.37801967; moderatebetter,strong+RMSEworse.
Noqualityexport, rawepoch0 tensorsEXACTsource437872df…; frozenreferencev2unchanged.
NoMAEonlycontroltrained; noisolatedMSEcausalclaim. Allreceipts/nestedhashesverified.

Architecturefallback ACTUALLYTRAINED: removeunusedscalehead21457params, add8rank
19456DOF, total2051556 vs2053557 (2001less). Projectioncapacity56→64, zero-output
initpreservesfunction, newrightdirectionsorthogonaloldspan; ALLoldusedweightstensors
unchangedafterfit.32768TRAINx16cachedpasses/512updates/1024/Adam3e-4WD0/cosine,
onlynewfactors learn, ownensembleMSE, trainprobe2048selection inclinit. No new
measuredlabels/encoderupdates. ProbeMSE.00656227→.00595653/E16. Fullval58811:
MAE.377478284 (source.378018638, .14294%gain),RMSE.576927406 (source.578306584,
.23849%gain), all3cellsbetter,weak/strongbetter,moderate+.208%within.5%guard.
NO_GO_RESEARCH ONLYminimumMAEgain.25%notmet; donotrelax/publishexploratoryaswinner.
Legacystrongguardstillfails(.76200038 vsold.75302644). MalMAE.381824214,
pointgain1.1382%,all3cellMAElower; pairedlocusCI[-.00796697,-.00103875]descriptive
notindependentholdout/multisearchcorrected. Moderate/RMSE/Pearson/SpearmanstillloseMal.
SourceCI[-.00094572,-.00019432]. Growthstage53.933454994s/cap360/GPU0.
Manifestconfigs/models/reg_lowrank_growth_research_v1.json runtime_loader=growth,
statusEXPLORATORY_NO_GO_MINIMUM_GAIN; checkpointartifacts/reg_lowrank_growth_v1/
candidate.pt SHA49eee84e12562f0c00045322d20a032ea3b63144a130387c8e5e2e75ecf684bd.
Newstandaloneload_growth/predict_reg_growth worksWITHOUTteacherweights, CLI3DNApass;
realcache/endtoendreloadmaxdelta9.54e-7. referenceconfigs/models/reg_lowrank_research_v2
andoldanchorPRESERVED. No promotion/defaultreplacement/publication.

Opt-inJointRChelper+2CPUtests: sameweights/all3views/gradientpreserved, strictevalBN.
CPUbatch1speedup1.251x,batch128.938x; GPUaftertraining33.833080929s/cap120:
batch1 1.2266x/1281.0088x/5121.0032x. Fullvalmaxdrift.00106454>predeclared.001,
mean.00007533, MAEdrift-2.405e-6 NUMERICnotlearnedgain. NO_GO_PARITY, no default
switch or thresholdrelaxation. Reportsartifacts/reg_joint_rc_{cpu,gpu}_v1.
13newCPUtests/RuffPASS, nestedhashes/receipts verified; allweights/dataignored/
LOCAL_USE, no thirdpartydata/code/download/GPU1/test/Gitcommit/publication.
Remainingoriginal58452.918421171s, newallocation0. No ongoing/follow-on jobs.
NextCOUNTONLY opportunity21foldableConv/LowRank→BNpairs save8384params; rank64→68
cost9728 gives2052900<=2053591. NOTimplemented/validated; firstfolding algebra+
paritytests/fullval numericcheck, THENnewtrainonlycapacitystudywithpinnedsource.
Do notcallcountauditnewmodel orresume failedmeasuredrecipeblindly.


Measuredv2 RECOVERY: coordinatorreceivedSIGTERM at422.692408872s, sourceofsignal
unknown; no model traceback. Durable checkpoint step1000/presentations511437,
notfirstfullval. Resume tests passed; explicit--resume invoked sameunchangedplan/
config/cumulative1488.0244cap, NOsource restart/newallocation. Allprevious422.6924s
charged. Keep polling actual execsession (new64837) for liveness/output, notonly
progressfiles. Needfinish2epochs; no biologicalresultfrominterruptedpartial.
ParallelCPU JointRC helper/tests2PASS: actualsourceFP32single median1.251x faster,
batch128.938x slower, outputparitypass; NOTdefault. GPUbenchmarkpreparedONLYafter
trainingcompletion, distinctbounded120s/no concurrentGPUtraining, sameoldallocation.


27Nov MEASURED v1 COMPLETED_NOT_ADMITTED (NO actual training epochs), supersedes
RUNNING2arms below. Actual BF16 profile2561179examples/s/9.14GB;5121659/s/17.19GB,
2armsx2full epochs projected2238.82s vs1169.71remaining, so refused; spent11.975596507s
charged/preserved. Agentinformeduser: prioritizeSINGLEbalanced full2epoch candidate,
MAE-onlycontrolNOTRUN; no isolatedMSEcausalclaim. Usermaxcontinuationauthorization,
trialcap20→25min insideexistingoriginalallocation, NOnewhours/reset. Notcutting
full2epochhorizon. Newversionreusesverified profile withsamebalancedobjective,
all config fields exceptarms/cap identical; oldsource/config/tests/protocol frozen.
scripts/run_reg_lowrank_measured_v2.py/configv2/docs/Reg_Lowrank_Measured_Execution_v2.md,
rootartifacts/reg_lowrank_measured_v2; cap1488.024403493s+spent11.975596507=1500s.
Remainingoriginal59488.194014435s. Fullonearm projection1254.41s, no newprofile.
7originalCPUtests+1v2profile-reuse/scope/packingtestPASS/RuffPASS. Same2454updates/
2full627661epochs/BF16true512/EMA/LR1e-5/WD0/evalBN/all3views/measuredMAE+.25MSE.
Source437872df… unchanged, no teacher/newdata/GPU1/test. Save/RNGreplay/quality/raw
selection asoriginalprotocol. Awaitactualtraining andfullreloadedexports/report.
Explicit--resume onlywithsamecumulativecap/inputs, NOautofollowon.


27Nov USERREQUESTED MEASURED REFINEMENT RUNNING. Source2.053557M/VALMAE.378018638,
configs/models/reg_lowrank_research_v2.json SHA437872df…db833fa preserved.
New src/minimol/training/lowrank_measured_refine.py +scripts/run_reg_lowrank_measured.py,
configreg_lowrank_measured_v1/docs/Reg_Lowrank_Measured_Protocol.md.7CPUtests/RuffPASS:
actualmeasuredgradient/no teacheruse, qualitynonregression/no fakecandidate,
bitexactmid-epochreplay optimizer+EMA/BNfixed, wallcut, SHA-before-load,
fulltwoarmadmission, reportpacking/orderchecks. Allnewinputs frozen atlaunch.
Two fixedmatched arms measuredMAE vsMAE+.25MSE; SAMEsource/seed11/actualbatch/loader/
LR1e-5/WD0/cosine/clip1/BF16/EMA. EACH2FULL627661trainpasses; val58811.
Allusedmeanweights train, includingbothbranches, butevalBN/dropoutfixed; all3
inferenceviews. NOteacher/Maltargets/newdata/test. Batch256/512training-only
profile and fullhorizonadmission; no shrinkingepochs. EMA.999**(actualbatch/128),
FP32validation. RawminMAEselectorincludesepoch0; qualityselectorNOinitialfake:
MAE<=source+old.5%cell/strata/RMSEguards, andeither>=.25%MAEgain OR both>=.5%
RMSE/moderategain; minRMSEamongpassing. Legacyguardreportedseparately.
Rootartifacts/reg_lowrank_measured_v1 oneSHARED1200sGPU0 cap, inheritedremaining
59500.169610942s,newallocation0/nobudgetreset/GPU1/autofollowon. Saveevery250and
full-epochRNG/ReplayStream/optimizer/EMA/selector; explicit--resume onlywithsame
cumulativecap/recipe, incomplete neverfullresult. Awaitadmission/fulltwoarmreport.


27Nov FREEZE+TWO IMPROVEMENTS COMPLETED/VERIFIED. Oldanchor preserved byte-for-byte,
configs/models/reg_lowrank_research_anchor_v1.json +ignoredcopyallSHAverified.
New output_sensitive2053557params (2.000034xsmallerMal4107183), VALMAE.378018638
vsanchor.381111869 (+.8116%gain), Mal.381824214 (+.9967%gain). All3cellMAE
.38502414/.34950456/.39952721 lowerMal. PairedlocusCIvsMal[-.00745319,-.00046024],
vsanchor[-.00412139,-.00203991], descriptiveNOTindependenttest/multisearchadjusted.
ResearchanchorguardsPASS/cell+allstrata+RMSEimprove; statusIMPROVED_RESEARCH_CANDIDATE.
LegacyoldcompactguardSTILLFAIL (strong.76592102 vsoldweakKD.75302644). No silent
promotion/guardrelaxation/universalSOTA. RMSE.57830658 vsMal.56956707 worse,
moderate.36234039 vsMal.34744702 worse; Pearson.90651536/Spearman.85192922belowMal.
Seconddiverse_repair2053237MAE.380970672, NO_GO_RESEARCH, anchorCIincludes0;
matched131072presentations/1024updates: widerrepairnotconvincinggain.
AtrainprobeMSE.00656275/E14 vsold.01345498,512TRAIN output-sensitive468rankoptions/
32layers, projectrank56vs24. Notjointoptimum/notsoleprojectcausalclaim.
Bothfixedarmscompleted,420.089048844s/cap900/GPU0, remainingold59500.169610942s,
NOnewallocation/reset/GPU1/test. Receipts/frozeninputs/nestedhashes+old/copiedanchor
verified.5newCPUtests/RuffPASS. Docs/Reg_Lowrank_Improvements_Result.md.
NEWresearchmanifest configs/models/reg_lowrank_research_v2.json points
artifacts/reg_lowrank_improvements_v1/output_sensitive/candidate.pt SHA
437872df6967f31157df8b48e9210ca1a4e76973630c207fa8fc7f9dfdb833fa.
Existingstandaloneload_lowrank/predict_reg_lowrank worksWITHOUToriginalteacherweights;
CLI3DNA +CPUreload32actualvalsmokePASS maxGPUdelta.00036258/mean.00006740(<.0005).
Allweights/dataignored/LOCAL_USE, no thirdpartyimport/publication/gitcommit.
No furtherfitlaunched. Nextpriority measuredsupervisedmoderate/RMSErefinement+
confirmindependentseeds, retainnewMAE/anchor guards. PureteacherKDcannotpromise
legacystrong/moderatevictory: fullteacheritselflosesonthesetwoendpoints.


27Nov USER REQUESTED FREEZE + TWO IMPROVEMENTS RUNNING. Current2053237/MAE.381111869
checkpoint/predictions/report/allocation/diagnostics copied to ignored
artifacts/reg_ensemble_lowrank_anchor_v1, allSHAverified; checkedmanifest
configs/models/reg_lowrank_research_anchor_v1.json. NOreplacement/promotion/release;
originalSHA b17a08c8… unchanged. New source src/minimol/training/lowrank_output_search.py,
scripts/run_reg_lowrank_improvements.py/configreg_lowrank_improvements_v1,
docs/Reg_Lowrank_Improvements_Protocol.md;5CPUtests/RuffPASS inclfailure restore,
output-sensitive importance, trainprobe exclusion, realexport/report packing.
Shared900sGPU0 cap withinoldremaining59920.258659786s; no newallocation/reset/test.
Aoutput_sensitive: same2048cal/8192repairx16/2048probe, ranks chosen by one-layer
outputMSE on512TRAIN inputs, greedyproxy NOTjointoptimum. Bdiverse_repair: oldranks/
RAWfactorization,32768repairx4 witholdprobe excluded. Both131072presentations/
1024updates/FP32/128/seed11/evalBN/no dropout/fixedteacherMSE, notfull627661epochs.
Neither startsfromfittedanchor. ProbecheckpointselectionTRAINONLY; final58811val
botharms reported. Researchimprovement vsANCHOR >=.25%MAE, negativeCI, .5%cell/
strata/RMSEguards; legacycompactguard+Malcomparison separately, notsilentlyloosened.
Rootartifacts/reg_lowrank_improvements_v1. Inputs/protocol/sources frozen atlaunch.
Awaitfulltwoarmreport; preserveanchor, oldfiles, allnegativearms; noautofollowon.


27Nov LOWRANK COMPLETED: REAL MAE IMPROVEMENT, BUT OVERALL GUARD NO_GO.
Own fixedensemble3703733→2053237 params (2.000345x smallerMal4107183).
Full validation58811MAE .381111869 vsoldcompact.386180711 (1.313%better ALL3cells)
vsMal.381824214 (0.1866%pointgain ONLY). Mal pairedlocusCI[-.00435240,+.00276448]
includes0: NOestablishedsuperiority. OldcompactCI[-.00779245,-.00240085].
Strong.77147376 vsold.75302644 (+2.45%worse), Mal.77191514 slightlyworsethannew;
RMSE.58259170 vsMal.56956707; Pearson/SpearmanalsoinferiorMal. Predetermined
promotionstatusNO_GO_PILOT; keepnewseparate researchcandidate, donotreplaceguarded
models orclaimallmetric/cell/testwin. First2cell MAE slightlyworseMal, thirdbetter.
16passesof8192TRAINrepair DNA (NOT627661fulltrainepochs),1024updates, chosenE14
ONLYbydisjoint2048TRAINprobe MSE .03203757→.01345498. Calibration2048TRAIN.
Allgradient/ranks/checkpointselection trainonly; finalvalidationafterselection,
NOtestinputs/labels. Complete184.453536169s/cap900/GPU0, originalremaining
59920.258659786s; NOnewallocation/reset/autofollowon. Receipts/inputs/nestedoutput
hashesverified.8CPUtests/RuffPASS. Sources/protocolfrozen; laterinferencefilesnew.
Selfcontainedcheckpoint artifacts/reg_ensemble_lowrank_v1/candidate.pt SHA
b17a08c8a410d20d576fbee6100188f5ecb50bc735d9105d68bbb6f78bded3eb; loader
src/minimol/reg_lowrank_runtime.py +scripts/predict_reg_lowrank.py doNOTneedoriginal
teacherweights. RealCLI3DNA smoke; batch/singlemaxdelta2.861e-6; CPUreload32actual
validation maxGPUdelta.00034586/mean.00007052 (<.0005). Filesignored/LOCAL_USE.
Result/nextsteps docs/Reg_Ensemble_Lowrank_Result.md; verified_summary+
additional_metrics inroot. Nextreasonedbranch output-sensitive samecaprankallocation
andmorediverseTRAINfunctionrepair, notrandomblocksorvalrankgrid. Currentproject
rank24localerror19.8% isdiagnosticNOTisolatedcause. ExactteacherimitationdoesNOT
promiseoldstrongguard: fullteacherstrong.76073629alreadyworseoldcompact.75302644;
realmeasuredsupervisedstrong/moderate/RMSEoptimization isseparatetask.


27Nov USERREQUESTED LOWRANK COMPRESSION RUNNING: new direction after peakfailure,
compress ALREADYFITTED ownfixed50/50ensemble, notaddanothercorrector/student.
scripts/run_reg_ensemble_lowrank.py, src/minimol/models/activation_lowrank.py,
configs/evaluation/reg_ensemble_lowrank_v1.json/docs/Reg_Ensemble_Lowrank_Protocol.md.
Train-activation covariance whitening+SVD+biasmean correction; greedy rank allocation
by normalized local error perparameter, NOTglobal outputloss optimum. Original
3703733→ACTUAL2053237 params (halfMal4107183),27factored affine/1x1layers.
Allunused inferenceweightsstillcounted. MeanOnlyReadout enables encodergradients,
sourcefunctionexact maxdelta0 on128actualtraininputs;6CPUtests/RuffPASS.
2048trainSHA-order calibration, next8192repair andnext2048trainprobe; no heldouts
forranks/gradients/checkpointselection. Repair16fixed passesof8192 ONLY, notwhole
627661train epochs; FP32/128/AdamW1e-4/WD0/cosine/clip1, fixedteacherMSEonly.
Fullmeanweights update in EVAL; no dropout/BNbufferupdate. Best selectedONLYon
trainprobeMSE inclinit. Later fullvalidation58811singlefinalexport, no test.
AdmissionPASS required265.636s vs868.10remaining, update.13194s, peak8.136GB.
One new900s cap insideoriginalremaining60104.712195955s afterall939.3461s
predecessor charged; NOnewallocation/reset/GPU1/autofollowon/publication.
Rootartifacts/reg_ensemble_lowrank_v1 coordinator835073 child835177; awaitreport.
Allnewsource/config/tests/protocol+teacher/parentreceipts frozen; donotedit.


27Nov PEAK POOL COMPLETED / NO_GO_PILOT; supersedes RUNNING below.
Six FULL epochs/3684 updates/3765966 presentations, 627661 train/58811 validation,
GPU0 BF16 truebatch1024, 1,884,483 params. Best trained epoch2 MAE .3866380669
vs initial .3861813655; epoch6 .3873890856. Both raw/guarded choose EPOCH0:
exports retain original source predictions, NOT a new improvement. No promotion.
Profile13.182819856s + execution939.346096662s =952.528916518s (cap1320),
no GPU1/test/new allocation. Receipts/frozen inputs/nested output SHA verified;
reloaded full validation parity PASS. 7 model/execution CPUtests +3 inputaudit
CPUtests/Ruff PASS. Result docs/Reg_Peak_Pooling_Result.md; verifiedsummary
artifacts/reg_construct_peak_pool_v2/verified_summary.json. Do not edit frozen
source/config/tests/protocols. No automatic follow-on job or runtime promotion.

OL15 INPUT-ONLY NOVELTY AUDIT COMPLETED/VERIFIED. 29991 exact-ID joins,
12293 approvedtrain matches, 2395 other raw train/val/test matches; 15303 exact/RC
novel across ALL raw inputs, but15000 project syn and only303 genomic. NOT
15303 eligible measured independent examples. Parent/near/design/layout/assay/QC
unresolved; training_eligibleFALSE. Source attributes+FASTA only2,259,919 network
bytes; member CRC/gzip/localSHA verified, NOT fullarchivechecksum. Source/input/
candidate-ID hashes verified. ReadtestDNAONLY foroverlap, NOtestactivitylabels,
NOmeasurementtables, NOtrainchanges. Rawdata/artifactsignored; attribution
LICENSES/OL15_Input_Audit.md, CC-BY-NC4LOCAL_USE. Result/nextgates
 docs/Reg_OL15_Input_Audit_Result.md. Nextdatawork: resolve synfamilies andheldout
parent/near-overlap FIRST, then assay/layout and measuredbarcode/replicateQC;
separateexpandeddata protocol, preserveexistingbenchmarks/excludefailedQC.
Do not invent superiority or launch another unbounded head/pooling sweep.


27Nov NEW ARCHITECTURE RUNNING: ConstructPeakReg1,884,483 (base+256signed
peak-residualpoolweights), notanotherexternalcorrector. SourceweakKDc7abdf6c…;
avg75→8pool extended avg+tanh(gchannel)*(max−avg). gzero givesEXACTsourceoutputs
on1024realtraininputs, max/meanparity0. Mathematicalequal-mean/different-peak
counterexample tested; actualbiologybenefit isHYPOTHESIS. CPU6model/replay/admission
testsPASS +1artifact-backedv2workerpacking/profile-reuse testPASS/RuffPASS.
Fullencoder/project/heads+newpool trainendtoend6fixedepochs, real627661train,
58811val, BF16truebatch1024 chosenONLYspeed/memory, baseLR3e-5/peak3e-4, cosine,
actualbatch-correctedEMA, measuredMAE. Raw/guarded selection initialincluded,
sameoldweakKDcell/strata/RMSEguards, strongerpriorMAE.38426096reference.
No extra6epochunchangedpoolcontrol: donotclaimisolatedcausalpoolgain; recipebundle.
Firstrootreg_construct_peak_pool_v1 COMPLETED_NOT_ADMITTED (NOtraining),13.182819856s:
profile5124550examples/s/6.72GB;10244576examples/s/13.37GB, finitepeakgradients.
Projected1168.693s exceededavailable1158.536s by10.158s; retainedall6epochs/margin.
Agentinformeduseroftotaltrialcaprevision20→22min insideEXISTINGoriginalallocation.
Oldplans/inputsuntouched. New scripts/run_construct_peak_pool_v2.py/root
artifacts/reg_construct_peak_pool_v2 reusesSHA-pinnedoldprofile; configallfields
exceptcap/authorizationverifiedsame. Cap1306.817180144s+charged13.182819856=1320s,
originalremaining61044.058292617s, NOnew24h/reset/GPU1/test/follow-on. Source
initializer verifiesSHA BEFOREdeserializing. Newsource/config/tests/docsfrozen;
docs/Reg_Peak_Pooling_Protocol.md +Reg_Peak_Pooling_Execution_v2.md.
Awaitfull6epochreport; explicit--resume onlywithsamecumulativecap/firstadmission.

27Nov CONTEXT HEADS COMPLETED/NO_GO_ALL, supersedes RUNNING below.
Rootreg_construct_context_heads_v1, runtime199.692793258s ofnewrequested600s cap;
remainingoriginal61057.241112473s, NOallocationreset/GPU1/testbenchmark.
base_only1,884,454rawMAE.38456381/strong.76854228; onlyguardedepoch0=unchangedbase.
plain2,039,033MAE.38429883/strong.76562351; conditioned2,039,129MAE.38426096/
strong.76926941, NOguardedepoch. ctx−plainCI[-.00036997,+.00031656] includes0.
227paramheadrecovers~87.65%priorobservedMAEgain; donotattributeallgaintodonorfeatures.
Same8192trainprobe strong.30918(base)→.29430(ctx), whilevalidationstrongworsens
.75302→.76927: posthoccorrectiongeneralizationfails; notproof ofuniquecause.
Close thishead/gate sweep. Existingruntime source manifestFROZEN/UNCHANGED.
Reusableignoredfeaturecache1.589GB sealedsource/order/SHA, no labelduplication.
Inputs/receipts/nestedexports/cacheSHAverified;10CPUtests/RuffPASS.
Result/nextsourcegates docs/Reg_Conditioned_Heads_Result.md; verifiedsummary+
posthoc_diagnostic.json inrunroot. No furtherautomaticmodel jobs.

27Nov SOURCEAUDIT ACTUALLYEXECUTED (notbulkdataimport):
scripts/audit_gosai_archive_inventory.py / minimol.data.range_zip independently
implemented; hardHTTP206/range/ETag/transfercaps, tested200refusal. 212ZIPmembers+
Training/ValidationREADMEs fetchedONLY30,163bytes of7.94GB; CRC/SHAreadmesverified,
wholearchiveMD5NOTverified. artifacts/reg_gosai_archive_inventory_v1 inclheader+
protocol_findings. Trainingfoldercontainsauthortrain/val/test, MUSTjoinapprovedIDs;
OL15extraIDs excludedfrompapertrain needseparateQC/expansiontrack; HepG2_neon
used vsdroppedlipofectamine; OL41cellplasmid/K562mixdetails matter; processing
versionsslightlydiffer. OL46 isauthorDESIGNvalidation, NOTourchrvalidation.
AttributesheaderhasID/coordinates/project/haplotype NOsequence: nextjoinFASTA byID,
full-length/vector/orientation+exactRC/near/parentnoveltyaudit before source-aware
split andanymeasurementimport. TrainingreadyFALSE, no newlabels/import/publication.
CC-BY-NC4LOCAL_USE; LICENSES/Gosai_Archive_Inventory.md. PublicTableS2webpreview
includedexistingchr7activityrows AFTERmodelselectionfinished; nofit/selectionuse,
doNOTclaim whollyunseenpublictest/newhiddenholdout. ZIPactivitytablesnotdownloaded.

27Nov USERREQUESTED NEXT SHORT STAGE RUNNING: explicit «продолжаемдалее» authorizes
newbounded600sGPU0continuation insideoriginalremaining61256.933905731s (NOnew
allocation; oldshared1200cap/spent1026.7323s preserved, notreset). Root
artifacts/reg_construct_context_heads_v1, scripts/run_construct_context_heads.py,
docs/Reg_Conditioned_Heads_Protocol.md. Allnewsource/config/tests/protocol frozen.
Threefixedarms20epochs/8192/AdamW1e-4/.01/cosine/seed11/measuredMAE: base_only
1,884,454/227headparams fromzero onoriginalbase; plaincontinued fittedprefix
2,039,033/18,563headparams; conditioned2,039,129/18,659 startsEXACTsameplainoutput.
Plainvsconditioned arematchedcontinuations; base_only ischeapnecessityreference,
notidenticalheadinit. Noextraencoderupdates/KD/testinputsorlabels.
BestmacroMAE andbestguardedMAE snapssavedseparately; guardreferenceoldweakKDbase,
allcell/weak/moderate/strong andRMSE<=1.005base. No candidateinventedifguardsfail.
Sealedpersistentfloat32features/base_mu ~1.590GB in ignored
data/processed/reg_prefix_features_v1; no duplicateexperimental labels; source/
order/code/cachemanifest identity+fileSHA/shape/finite checks before reuse.
6CPUtestsPASS/RuffPASS (cache/inferenceparity/counts/guards/fit/deadline/init).
AdmissionPASS profile4917examples/s, projected331.50s vs581.45sremaining;256GBdiskfree.
Awaitreport/fullreloadedvalidationexports. No additionalautomatictrials/release.

27Nov THREE STAGES COMPLETED / NEW ARCHITECTURE PROGRESS, supersedesRUNNING below.
docs/Reg_Compact_Architecture_Progress.md; verifiedsummary+matchedvalidationmetrics
in artifacts/reg_compact_progress_v1. New2,039,033two-pathprefix bestmacroVALMAE
0.3843357942 vsold1.884M0.3861807105, ~.478%gain/ALL3cellsbetter; Mal0.3818242143
stillbetter(~.658%gap). Parameters2.014xsmallerMal4.107M, NOTspeedclaim.
KDprefix0.3843698041, measuredMAEprefix0.3843357942 essentiallysame; bothNO_GO due
strongregression: measuredstrong0.76543713 vsold0.75302644(+1.65%), KD.76140569.
RMSE/Pearson/Spearmanalso slightlyworse vsoldcompact, Malbetterallthese.
Do not claim broadqualitywin/release or blameonlyteacherloss. Fixedpred>=2gate
worsenedMAE.38494986; discardedCPUdiagnostic/no extratraining.
Stagecost716.137830826+155.642911761+154.951552018=1026.732294605s inshared1200cap,
remaining173.267705395<conservative252.64snextfeature/run; nofourthtraining/reset.
Inputs/receipts/nestedmodel+cachehashesPASS;19CPUtestsPASS/RuffPASS.
NewConditionedConstructPrefixReg CPUprototype2,039,129 (+96 contextweights) exactly
preservesfittedprefix initially; receivesbaseoutputs ascontext, NOTTRAINED.
Nextboundedtest shouldpairconditionedvsbaseline-onlyhead and reusefeatures,
checkstrong/RMSE/rank notonlymean. No automaticfollow-on ornewGPU1/test/release.
Selfcontainedresearchruntimeimplemented: reg_prefix_runtime.py, predict_reg_prefix.py,
configs/models/reg_prefix_research_v1.json pinsmeasuredMAEprefix; CPUrealweights
smoke3inputsPASS/maxsinglebatchdelta9.536743e-7, nooriginalensembleweightsrequired.
Manifest/modelcardLOCAL_USE/researchonly; testDNAsfirststageONLYdenylist, noheldlabels.

27Nov PREFIX KD COMPLETE:2,039,033params,20head epochs/1540steps, bestepoch14,
fullreloadedVALMAE0.3843698041 vsbase0.3861807105 (~.469%gain), ALL3cellbetter.
K562.39035745/HepG2.35660060/SKNSH.40615136. locusCI[-.00232505,-.00135115].
BUTstrong.76140569 vsbase.75302644(+1.11%) => NO_GO_PILOT despitebettermean.
runtime155.642911761s. OnefixedCPUgate(maxbaseprediction>=2 disablescorrection)
worsenedMAE0.38494986 andstrongstill.75945135; discard/noGPU/newmodel for thatgate.

27Nov PREFIX SUPERVISED CONTROL RUNNING: samearchitecture/frozenbase/donorprefix,
sameheadinit/seed/optimizer20epochs/8192, measuredMAE-only insteadofteacherMSE+.1Huber.
Purpose: determineifKDcopyingteacherstrongerrors is blocking thisnewfeaturepath.
scripts/run_construct_prefix_supervised.py; rootreg_construct_prefix_supervised_v1;
docs/Reg_Prefix_Supervised_Control.md.3CPUtestsPASS includingteachertargetchanges
cannotalterlearnedweights; totalprefixmodel/fit tests8PASS. No codechanges to
completedfrozenparents. Residualsharedcap328.219257413s after716.137830826+
155.642911761; allthisturnGPUstagesstillboundedbyoriginalshared1200s. No new
hours/GPU1/test. Sourcec7abdf…oldweakKD anddonor469db…unchanged, cachedteacher
predictionsONLYdiagnostics incurrentcontrol. Awaitreport; noadditionaltrials.

27Nov NEIGHBORHOOD COMPLETED/WEAK SIGNAL: runtime716.137830826s, all627661novel
trainmutants accepted/noexactRCcollision. 3epochs/3681steps, bestVALMAE0.3858618001
vsoldweakKD0.3861807105(~.083%gain), butNO_GO_PILOT: <.25%admissiongain and
weakstratumregression~.517%vsoldweakKD. TeacherfitVALMSE0.03280→0.03119;
traincleanMSE0.01187→0.00991, mutant0.01390→0.01190. Sourceidentity/targets/masks
verified; testINPUTSreadONLYforblacklist, noheldlabels/newexperimentalmeasurements.
Do not market this tinyvalidationgain as victory; newstudentnotonpublictest.

27Nov STRUCTURAL PREFIX CORRECTION RUNNING afterreviewofabovecompletedNO_GO.
src/minimol/models/construct_prefix.py: frozenbestweakKDConstructbase+frozen
trainedExpandedstem/firstGatedBlock/pool+576→32→3learnedzero-initcorrection.
Total2,039,033inferenceparams (allfrozenincluded), only18,563trainable.
Exactbaselinepredictionpreservation, frozenstate/BN/dropout, cached/reloaded
parity3CPUtestsPASS; fixed-headfit/deadline2testsPASS/RuffPASS. This transfers
actualdonormotifs withoutrewritingbase; notjustnewrandomgate orlosscoefficient.
docs/Reg_Prefix_Correction_Candidate.md; scripts/run_construct_prefix.py,
root artifacts/reg_construct_prefix_v1. Requirescompletednegativeparent;
residualsharedcap483.862169174s after716.137830826s, total1200unchanged.
Oneprofile+fulltrain/valfeaturesinGPUmemory+20fixedheadepochs/8192/AdamW3e-4,
teacherMSE+.1measuredHuber, bestzero-correctionparentincluded, fullvalexportparity.
Sourcec7abdf6c…/oldweakKD, donor469dbdf…/Expanded; newwholearchitectureweights
saved, no teacherensembleat inference. Noheldlabels/testread/newbudget/GPU1.
Awaitreport; doNOTeditfrozenprefixfiles while running. Noextraautomatictrials.

27Nov SUBSTANTIVE NEXT RECIPE RUNNING: train-neighborhood own-ensemble distillation,
docs/Reg_Neighborhood_Distillation.md; scripts/run_construct_neighborhood.py,
root artifacts/reg_construct_neighborhood_v1. Motivation: ensembleVAL0.37486
vsstudent0.38618 andMal0.38182; needrecover~39%student→teacher gap. PreviousKD
sawonlysamecleantrain; DEGU/AlphaGenome supportaugmented-inputteacher supervision
as hypothesis, not guaranteedwin/fullDEGUuncertaintymodel.
Studentunchanged1.884M; sameRCinit/seed11/3epochs/3681steps/BF16/512/lr1e-4.
Generateone1%SNVneighborpertrainparent, preserveNs/length/padding; blockexact/RC
againsttrain/validation/testINPUTSONLY andgeneratedvariants. TestparquetreadsONLY
sequencecolumnforblacklist; NOtestlabels/activity/SE/metrics. Surrogatesnotmeasurements.
Trainmixed50%clean/50%mutant; teacherMSEonboth+.1measuredHuberONLYclean.
Statelesscoinpreservesparentsampler/modelRNG; sameoldparentorder/exposurecount,
buthardlabelcoveragechangedexplicitly. Mutantsrawmeasuredlabelsremoved/masked.
9CPUtestsPASS includingexactresume/labelgradientfirewall/mutations/RCcollision/
parentorder/realreport-schema+wholeworkerpackingpreflight; RuffPASS.
GPU0only, overallcap1200s includesteacherprofile/caches/student/export, inherited
originalremaining fromcompletedlossrecovery minus475.779804877s, noreset.
AdmissionrequirescachedteacherFP32parity+actualthroughput andfull3epochprojection;
NOT_ADMITTEDifinsufficienttime, noautotruncation orfollowon. Teacherfromownfixed50/50,
source/checkpoint/order/hashpinned; generatedcachemanifestboundtoresumeidentity.
Do NOTeditanynewpinnedsource/config/doc/testswhile stage runs. Await report;
NOtest-basedselection orreleaseclaim. Trainneighborfitandvalteacherfitlogged.

27Nov LOSS COMPARISON COMPLETED/NO_IMPROVEMENT, supersedes RUNNING below.
artifacts/reg_construct_loss_pair_recovery_v1/report.json + verified_summary.json;
docs/Reg_Compact_Loss_Result.md. Both3epochs/3681steps; bestNEWepochMAE:
measuredMSE0.3897672100, authorL1KL0.3873065223. Both worse thanstarting
0.3869087765; bothselectedparent(best_step0), NOTnew0.38691gain. Previousbest
compactweakKD0.3861807105 remainsunchanged; Malval0.3818242143 notbeaten.
BothNO_GO_PILOT, completedrecoveryreport. Inputs/receipts/nestedoutputsverified;
11CPUtestsPASS/RuffPASS. Executioncost474.799393926+475.779804877=950.579198803s,
originalcap1200s/noreset, GPU0only, noGPU1/test/automaticnexttrial.
Do not rerun originalfrozenbuggylauncher; MSE was fullyreusedwithoutretraining.
Onlyshortrefinementrejected, NOTproofthatfromscratchL1KL/MSEcannotwork.

27Nov LOSS PAIR RECOVERY: original stage FAILED AFTER MSE completed3epochs,
due launcherreportpacking KeyError(previousweakKD alreadymetrics, not nestedbest).
MSElastVALMAE0.3903406771, bestretainedinitial0.3869087765; no modelgain.
Oldfrozeninputs/resultsunchanged. Newentrypoint scripts/run_construct_loss_pair_recovery.py
root artifacts/reg_construct_loss_pair_recovery_v1, onlyauthorL1KL3epochs;
MSEreusedwithouttraining and individuallySHApinned. Residualcap725.200606074s
after474.799393926s parentcost, total1200s unchanged; GPU0only/noautotest.
Newartifact-backedCPUtestPASS executesreportassemblywithfake_refine beforelaunch,
checksrealpreviousreportshape,botharmsandMSEreuse. docs/Reg_Compact_Loss_Recovery.md.
RUNNING status supersedes previous loss-pair note below; do not rerun originalbuggy
frozenlauncher or resetbudget. Await finalrecoveryreport; do noteditpinnednewfiles.

27Nov COMPACT LOSS PAIR RUNNING at user request to improve small model and check
Malinois loss. docs/Reg_Compact_Loss_Comparison.md; scripts/run_construct_loss_pair.py,
root artifacts/reg_construct_loss_pair_v1. Published checkpoint metadata confirms
L1KLmixed(alpha1,beta5,reductionmean), NOTpureMAE/MSE. Existing oldGated L1KL trials
are acknowledged; new paired refinement specifically targets current Construct1.884M.
Twoarms measuredMSE / exactnormalizedauthorL1KL, sameoriginalRCinit/seed11,
3epochs/BF16/512/AdamW1e-4/cosine, no teachers, uniform627661train, MAEvalbest.
10CPUtestsPASS including objectivegradients/maskedNaNs/exactmid-epochresume botharms;
RuffPASS. GPU0free atlaunch; GPU1excluded. AdmissionPASS projected1129.24s within
remaining1167.27s. Sharedstagehardcap1200s, inheritedoriginalbudget minusprevious
477.9293s, noreset/automaticfollowon. Stagecoordinator489944/child490060 atlaunch.
Do NOTedit any newsource/config/test/planwhile running (frozen). Testunopened;
historical3epochL1control reused, newdirectcontrastMSEvsL1KL withmatchedsteps.
No promise of winning: inspect bothvalidationcell/strataMAE andRMSE beforecontinuing.

27Nov MODEL STATUS CHECK: teacher_regression_v1 has now COMPLETED, superseding
RUNNING notes below. 3epochs/3681steps, 477.92929475s coordinator walltime,
1,884,227params. BestVALMAE0.38618195063935484 versus previous weakKD
0.3861807105150516: essentially unchanged/slightly worse. Historical supervised
control0.3869067018101122, improvement~0.1873%, insufficient admission;
NO_GO_PILOT, releaseNOT_READY, testNOTopened, automatic_follow_onFALSE.
Train-probe teacherMSE0.01187108→0.00983773, valteacherMSE0.03280126→0.03206931:
stronger imitation works but does not deliver material validationMAE improvement.
Keepfixedensemble as current MAE winner; do not claim compactstudent beatsMalinois.

27Nov NEW USER DIRECTION: evolve into Minimol-Env, an environment platform for
training compact models and tool-using LLMs on molecular/biological decisions.
Current architecture, commands and ordered follow-up: docs/Minimol_Env.md.
New code src/minimol/environments/{types,selection,bundles,adapters,server,rollouts}.py;
scripts/{build,rollout,serve}_minimol_env.py. Budgeted retrospective selection,
query-only disclosure, explicit experimental-fit/measurement/surrogate/synthetic
provenance, submit/abstain, Gymnasium + local HTTP + TRL factory adapter.
12CPUtestsPASS/RuffPASS; real train bundles SatMut16 + Lipophilicity16,
32random episodes/128queriedvalues; real Gym+HTTPsmokePASS on both.
artifacts/minimol_env_v1/status.json records source and manifest SHA.
No new downloads/test labels/GPUtraining. Behavioral SFT is NOTexpert evidence.
Private outcomes stay ignored/host-only; in-processPython is NOT a sandbox.
Installed TRL0.27.2 has NO environment_factory: adapter tested standalone,
end-to-endGRPO NOT_READY; isolate dependency upgrade + tiny integration smoke
before actual LLMtraining. No shared global tools across parallel generations.
Next: fixed train/development decision benchmark with matched query budgets,
group/scaffold separation, simple acquisition baselines, then short bounded
learning pilot. Retro verifier scenario pending existing rights/visibility gates.
Existing model protocols/frozen inputs remain intact. Do not reinterpret this
platform direction as permission for unlimited GPU jobs or public data release.

27Nov ENSEMBLE LOCAL INFERENCE IMPLEMENTED alongside20minstudentpilot:
src/minimol/reg_ensemble_runtime.py, scripts/predict_reg_ensemble.py,
configs/models/reg_ensemble_research_v1.json, docs/Minimol_Reg_Ensemble_Research_Card.md.
JSONL{id,sequence}→rawactivity3cells+metadataSHA/units/context; nofakey/labels,
1–200ACGTNstrict/no truncation/fixed200mask, checkpointflanksdecodedfrombuffers,
no boda/constantsreadforruntime. BothcheckpointSHAverified, noexternalURLweights.
5runtime/metricunit testsPASS+5teacherobjective/replaytestsPASS, allnewRuffPASS.
RealpinnedweightsCPUCLI smoke3inputsPASS, singlevsbatchmaxdelta1.9073486e-6;
artifacts/reg_ensemble_runtime_smoke_v1/report.json. PlumbingtestNOTqualityevidence.
Prototype isLOCAL_USE/researchonly, no publishing/clinicalcalibrationclaim.
StrongstudentstageRUNNINGrootreg_construct_teacher_regression_v1,
lastconfirmedstep700/358400presentations/epoch0; no completednewmetricyet.
Keepallnewpilotinputs frozen, noautotest orsecondtraining. Do NOTmixruntime
researchprototypewithpublicreleaseapproval orchangefixedensembleweights.

27Nov POSTWIN DEVELOPMENT: user asks«какэто всёкручесделать». Plan
docs/Reg_After_Ensemble_Win.md: preservefixedMAEreference, strongerstudentobjective,
portablelocalinference, futureFAIRruntimeoptimization/independentpanel.
Foundpreciseoldlosslimitation: rawMAE+.5boundedHuberKD per-exampleoptimumstilly;
sharednetworkNOTidenticaloptimization, butteacherimitationnotstronglytargeted.
NewteacherMSE+.1measuredHuber(beta.5) objective, pointwise|mu−teacher|<=.05.
Source/cache/seed/LR/epochs/samplerunchangedvspriorcontrol; no newteacherweights.
OneSHORT1200sGPU0stage scripts/run_construct_teacher_regression.py,
root artifacts/reg_construct_teacher_regression_v1;3epochs/BF16/512/lr1e-4,
historicalmatchedsupervisedcontrolREUSED (notrerun), previousweakKDbestalsogate.
Train8192probe+valteacherMSEeachstep; preserveRNGarounddiagnosticforwards.
5CPUtestsPASS/RuffPASS, includingpointwisegradproof+fullmid-epochreplay.
No newbudget, benchmarkremainingcarried. No automatictest/secondtrial/lambdaHPO.
Improvementgatesunchanged; publictestalreadyknown, currentstudentselectionVALonly.

27Nov FIXED ENSEMBLE BENCHMARK COMPLETED / receiptsverified59.270873603s.
docs/Own_Ensemble_Benchmark_Result.md; root artifacts/reg_own_ensemble_benchmark_v1.
UserdirectedtestNOWOPENED forFIXED50/50ensemble(originalRC+oldExpanded), NOTstudent.
All62582publictest:ensembleMAE0.3405725421vsMalinois0.3454403068(~1.409%better),
ALL3cellMAEandSpearmanbetter; pairedlocusCI[-.00802875,-.00180603]. Published
Malinoisfreshval/testpredictionsEXACTcachedreference(0meanabsdelta). No testweightfit.
NOTALLMETRICS:RMSE.52375219>.51872785,Pearson.87933373<.88389720,
moderate.35106427>.34119700,strong.78276116>.77651569. Choice/regret/NLL/ECEworse.
Brier.07360198<.07389105tinygain,butCIcontains0. Ensemble3703733vsMal4107183,
only9.82%fewerparams;GPU5.90xslowerFP32/128,CPU3.13xslowerbatch1. Oldguardsnotpassed,
releaseNOT_READY,nofreshindependentholdoutclaim. KeepownensembleasMAE-winning
fixedPUBLICtestreference, NOTuniversalSOTA/compact2xvictory. No automatictraining.
Student1.884MteststillNOTevaluated bythisrequest. Remainingtasksoriginaldiagnosis
pretesttrain/val:weakKDgradientlimits+trainteacherfitnotlearned; nextteacher-dominant
objectivewouldneednewboundedprotocol andvalidationonlyselection, no testtuning.

27Nov USER-DIRECTED ENSEMBLE EVAL: user asks«протести побеждаетлинашансамбльво
всёмпрямоисходныйmalinois». This newlyauthorizes fixed50/50comparison onKNOWN
previouslyinspectedPUBLICtest aswellasval. Not releasegatecompletion; doNOT tune
ensembleweights ontest orrewriteoldNO_GOprotocols. docs/Own_Ensemble_Fixed_Benchmark.md;
script scripts/benchmark_own_ensemble.py; root artifacts/reg_own_ensemble_benchmark_v1.
BothowncheckpointweightsandpublishedMalinoisrecomputed, all62582test+58811val,
MAE/RMSE/Pearson/Spearman/cells/strata/choice/regret +sameval-onlyeventcalibration
Brier/NLL/ECE/AUROC/AUPRC +GPU128/CPU1timing. ThreeCPUtests/RuffPASS.
Cap600sGPU0only, originalbudgetcarried; no newtraining. ReleaseNOT_READYpending
independentpanel, historicalteacherexposureuncertain/Bassetancestrydisclosed.
Observephase.json/progress.json/execution; testaccessrecordedBEFOREtestinference.
No automaticnexttraininguntilbenchmarkresultunderstood. Earlierstatement
«newfamilytestnotopened» superseded ONLYwhen thisfixedbenchmarkopens it.
Priornewtaskdiagnosticcompleted artifacts/reg_distill_fit_diagnosis_v1/report.json
cost8.018110262s, charged. TrainteacherMSE .0122578→.0114866, valteacherMSE
.0327940→.0330213: studentbarelylearnedensemble/generalizationnotimproved.
Codeanalysisfinding (notnewexperiment): oldrawMAE+.5SmoothL1KDhasper-example
KDgrad<=.5 versusMAEgrad1, so pointwiseoptimumremainsgroundtruth, cannotforce
teacherfit. Nextrecipewouldneedteacher-dominantregressionobjective; notlaunched.

27Nov OWN DISTILLV2 COMPLETED NO_GO_PILOT, receiptsverified. cost1147.835626365s
plusv1failed24.086110621s+diagnostic21.687095449s =~19.9mintotalshortallocation.
Both3fullepochs/3681steps. Supervisedretainsinitial0.3869067018; distilledbest
0.3861807105epoch2,1884227params,checkpoint
artifacts/reg_construct_own_distill_v2/distilled/candidate.pt sha
c7abdf6c033242dc48a040b617dcef85e3bea0a48df042d398e35d7d71b80bb9.
NewbestcompactDEVELOPMENTcandidate; NOTrelease/testchampion. Gainvscontrol~.1876%
missesfixed.25%pilotthreshold. PairedlocusCI[-.001119807,-.000311121]negative,
cell/stratumcontrolguardswithin.5%,butMalinois0.3818242143stillbetter(~1.141%).
Ownensemblefreshval0.3748619659,3703733params,moderateguardfails; doNOTclaim2xsmall
victoryfromteacher. No test/3freshencoderseeds/automaticfollowon. Original
testchampion0.3611443531 preserved; newfamilyteststillNOTopened.
Belowown-distillRUNNINGentrieshistorical. Fullgainnottransferredto1.88M.

27Nov OWN DISTILL VERSION2 REPAIR: v1 failed BEFOREfit/teachertraincache due
strict1e-4maxexportparity, cost24.086110621s preserved. SeparateFP32paritydiagnostic
21.687095449s foundmaxdelta.00273609,meanabs.000147696,macroMAE.38690874;
samevalueswithcudnnbenchmarkTrue/False inoneprocess; exactkernelcauseunknown.
DoNOTassertaoneflagfix. V1frozenunchanged. Newv2launcher
scripts/run_construct_own_distill_v2.py/rootartifacts/reg_construct_own_distill_v2,
configv2 +docs/ConstructReg_Own_Distillation_Repair.md + helper
construct_teacher_parity.py. Numericalparityboundmax.005/mean.0005/EACHcellMAEdelta1e-5,
strictsourcehash/sequence/y/groupidentitystillrequired. SixCPUtestsPASS/RuffPASS.
Recipe/teacherblend/gatesunchanged. TotalcapNOTRESET:1754.22679393s=1800−failed−diag.
Bothcostsdeductedfromoriginalbudget; noextraallocation. ValidatefreshBOTHteacher
predictionsbeforetrain; no teacherpredexportedassmall-modelvictory.

27Nov NEW SIGNAL / OWN ENSEMBLE DISTILLATION peruser«победим...делаемскорее».
Fixed50/50ofourRCConstruct1.884M+oldExpandedResidual1.8195M yields sameval
MAE0.3748628436 vsMalinois0.3818242143, cellsALLbetter. PairedlocusCIvsMal
[-0.01033521,-0.00375441]. BUTmoderate0.35738417vsMal0.34744702 remainsworse;
fullqualitygateNOTpassed. Ensemble3703733params/3forwardviews, NOT2xsmaller,
notnewtestevidence. DoNOTclaimcompactsuperiorityfromthismean. Noensembleweightsweep.
Plan docs/ConstructReg_Own_Distillation.md; launcher scripts/run_construct_own_distill.py;
root artifacts/reg_construct_own_distill_v1. Student1884227params sourceRCbest.
TeachertrainONLY cachedpredmean, originalexperimentaltrainlabelsunchanged.
MalinoisNOTusedfortrainloss/targets. OldownteacherhasBassetpriorancestry/LOCAL_USE.
BeforefitfreshinferencevalmustreproduceBOTHsavedcheckpointpredictions/identity;
oldsummarynpzhasno sequencehash, so matchingy/groupsaloneisinsufficient.
Botharmsfull627661uniformtrain3epochs,seed11,BF16/512,lr1e-4cosine;
controlrawMAE vsrawMAE+.5SmoothL1beta.25todetachedownteacher. No newparameters.
Stagecap1800sinclteacherprep+bothfits, originalremaining64973.072510189s carried,
no newallocation/old4334sreserve. Admissionfull3epochs+30%margin+160s; nocut.
4CPUtestsPASS/RuffPASS:teacherrowalignment/masks/stopgrad/mid-epochallstatesreplay.
GPU0only, testCLOSED, noautoextensions/test/seeds/lambda/teacherweightsweeps.
Thisisanexploratorycompressionpilot, NOT completionofstrictoldFteachergates.

27Nov CONTEXT PILOT COMPLETED NO_GO, receiptsverified. Root
artifacts/reg_construct_context_pair_v1/report.json; cost1016.1865102s(~16.9min).
Botharms3fullepochs/3681updates. Trainedcontext1.968Mbestepoch3val0.3875730834;
trainedbasebestepoch3val0.3877273096. Both WORSEthanparent0.3869083652, soexported
best_step0 retainedinitialsource (contextgatesZEROidentity). Identicalexported
predictions/pairedCI[0,0] refersretainedparent, NOT independenttrainedequivalence.
No usefularchitectureextensiongaininthisshortwarmstartprotocol; notproofagainst
freshtrainingforallrecipes. Preserve1.884MRCcandidate0.3869083576asbestnewfamily.
Malinois0.3818242143,ours+1.33154%; no test/confirmations/release; noautomatic
width/LR/longertraining continuation. BelowcontextRUNNINGentrieshistorical.

27Nov OTHER-DIRECTIONS INVENTORY completed byuserrequest; see
docs/Data_Portfolio_2026_11_27.md and artifacts/data_portfolio_2026_11_27/report.json.
No newtraining/bulkdownloads; currentReg+RetroRankprotocols preserved.
Importantrediscovery: realTDC22endpointcaches+5.3MGNNandXGBoostrunsalreadyexist,
Octaudit3GNNwins/14XGBwins/5missingprimary(onevalidationseed). SIXendpointtables
hadmodifiedofficialtest; restoreofficialtest/purgeconflictingTRAINbeforeclaims.
Defaultadmet.yamlSTILLsynthetic: do notaccidentallytrainitforrealADMET.
SatMut28932variants+0.9Mpaired/map actualtrainedpilots,NOT_READY; lenti310169train
and0.894Mtrainedmodel; SHARPR301503trainready,butoldGosaitransferNO_GO.
Sahu2022record5101420CCBY4 confirmed,3.486GBarchiveNOTimported; goodnextCPU
archive/tableinventorycandidate. SuRE/PARMprocessedendpoints identified, notimported;
avoidsharedorigin doublecount. Siraj15297965andGosai10698014CCBYNC4confirmed,
notautomaticcommercialrelease/independentnewdata; noveltypurgepending.
NewRNA5UTRGSE114002/ProteinGymfuturecandidates, terms/importNOTaudited.
CDS0.989F1isSYNTHETIC8valwindows,NOTrealgenomeevidence. RefSeqneededbeforetraining.
SuggestednextmolecularslotONEADMETendpointafterrepair; Editmostpreparednewbiotask.
DoNOTeditoldfrozenregistries/configs just torefreshstatus; currentportfolioisnewfile.

27Nov NEW ARCHITECTURE PILOT peruser«продумай и сделаем круче модельку».
docs/ConstructReg_Context_Pilot.md; scripts/run_construct_context_pair.py;
configs/evaluation/reg_construct_context_pair_v1.json;
root artifacts/reg_construct_context_pair_v1. ConstructContextReg=1968467params,
base1884227+84240sixinsert-awareglobalcontextgates, still<=halfMalinois.
Eachgate whole/insertmean→24→C, 1+tanh, zeroexpand exactidentity. SourcebestRC
candidate0.3869083576 preserved. Noexternalweights/softwarecopied. CPU4testsPASS:
initialbitwiseparityvariablelength, learninggradient, strictsharedload, replayallstates.
RuffPASS. Matchedbase/context3fullepochs627661uniform, batch512BF16singleviewtrain,
evalFP32/128twoRCmean; sharedlr3e-5/newgates3e-4, sameRNGafterconstruction,
EMAexposurecorrect. Thisiswarmstartarchitecture+optimizationrecipe, notfreshseed.
GPU0only/stagecap1800s/noautofollowons/testclosed. NOnewallocation: parentremaining
67241.038927993 minusRC1251.779907604, oldseparatereserveuntouched.
GPUprofilemustproveexactparity/finitelearnablegates/memory andadmitbothfull3ep
beforetraining. NOT_ADMITTEDifcostbad; no horizoncut. Stageinputsfreezeonlaunch.
Pilotgo:>=.25%vscontrol+pairedCIupper<0+allcell/stratumguard0.5%; separatelyMalinois
target. IncompleteNOTcomparable. No automaticlambda/width/LRsweepafterNO_GO.

27Nov PLATFORM SCOPE: user wants broader molecular+bio model family. Strategy
docs/Minimol_Platform_Strategy.md: Seq(Reg/laterRNAproteinCDS), Mol(endpoints),
Retro(search/rank), Decision(typedworkflow). TwoactiveproducttracksReg+RetroRank;
shareddata/eval/SDKinfra, no automaticnewGPUbudgets/publishing/chatcreation.
Othermodalitiesroadmap, notimplementedclaims. Keepall frozenprotocolsunchanged.
RCpairCOMPLETED, receiptsverified:1251.779907604s; both2epochs/4906steps.
Controlbest0.3876277014(initialretained); RCbest0.3869083576(epoch1), gain0.185576%,
pairedlocusCI[-0.00136870,-0.00007238]. DevCIwithbestselection/oneexistingencoder,
notfreshseedsconfirmation. ModerateRC0.37795402vscontrol0.37154873(+1.72394%).
NO_GO_PILOT: misses0.25%gain ANDmoderateguard; doNOTautocontinue/sweeplambda.
Currentbestnewfamilydevelopment0.3869083576, Malinois0.3818242143(+1.33154%ours),
1884227params2.18xsmaller; no newfamilytestresult/testNOTopened/releaseNOT_READY.
RetroRankuntrained/publicauditonly remainsseparatetrack. BelowrunningRCstatushistorical.

27Nov SEPARATE RETRO TRACK STARTED atuserrequest«прорабатывать...тожеотдельно».
Plan docs/RetroRank_Implementation_Plan.md; dataattributionLICENSES/RetroEnv_Attribution.md.
No newchat created (separatetrack inthisrepo), noGPUtraining/RL orRegbudgetuse.
PinnedLiteFold/RetroEnv-Curated59e54ce336297dca637e0d69b6b71eddd1c6c820;
config configs/data/retroenv_curated_v1.json; fetch/audit_retroenv_curated.py.
7public/metadatafiles5225375bytesignoreddata/raw; NOprivateroutes/answersdownloaded.
Audit artifacts/retroenv_public_audit_v1/report.json PUBLIC_TARGET_AUDIT_PASS:
13200train/150val/150iterationtest/300finalheldout; task/parent/canonicaltarget
overlapnone, Morganr2/2048Tanimoto>=.9near-overlapnone. FoursharedtargetMurckoscaffolds
warn; upstreamscaffoldgroupsnotreproduced. Patent/reaction/intermediateauditPENDING,
training_readyFALSE. Evaluationtargetsreadforidentityonly, NOhiddenansweraccess.
Prototype src/minimol/models/retro_rank.py =1403521params UNTRAINED, optionconditioned
fingerprintMLP, mask/abstain/permutationequivariant; no claimcalibratedsuccess.
5CPUtestsPASS/RuffPASS. NextR0verifierlicense+visibility /R1CPUsearchbaseline /
R2trainlabels(witnessalternativesNOTautomaticnegatives)/R3shortpilotonlyaftergates.
Do not edit frozenReginputs/licensecentralregistry. PreservecurrentRCpilotprotocol.

27Nov LATEST DIAGNOSIS/PAIR: fastfinish completed771.011782009s, best0.3874453565
epoch2/stop5 vsparent0.3876301356. PairedlocusCI[-0.00086804,+0.00047606]
includeszero; NOT reliablemethodwin. Moderate worsened0.37155→0.37988; strong
improved0.76899→0.75589. TestNOTopened. Receiptsfastfinishverified.
User«ну давай разбирайся что нужно сделать» => completed diagnostic
artifacts/reg_construct_diagnosis_v1/report.json,18.043400879s. Moderatebiasnearzero,
predictionvariancehigherthanMalinois; evenvalidationfitted5groupfoldaffine0.3864179
stillworse. This affineisDIAGNOSTICONLY/NOTcandidate/noexport/nottrain-only.
Originalmoderatecontributes+0.00868519gap; weak/strongoffset. Trainprobe8192
MAE0.21171 vsval0.38763. Viewdisagreementmoderate0.27638, residualerrorrho0.146
(notcausalproof). PosthocRCmean alreadyhelps~0.399→0.37155moderate.
OneSHORTmatchedpilot: docs/ConstructRegV2_Diagnosis_and_RC_Pilot.md,
scripts/run_construct_rc_pair.py, configs/evaluation/reg_construct_rc_pair_v1.json,
root artifacts/reg_construct_rc_pair_v1. Botharmsparentoriginalcheckpoint,
uniformfull627661,2epochs,seed11,256unique/512viewBF16batch; sameMAEbothviews,
candidateadds0.1smoothL1beta.25consistency. Model1884227unchanged. Matchedcontrol
weight0; no sampling/data/architecturechanges. Stagehardcap1800sGPU0only; noextra
allocation or oldreserveuse, cumulativereplay.4testsPASS/RuffPASS; inputsfreezeonlaunch.
Admissionbasedmeasured4718viewex/s+30%margin+200seval. Incompletearmscannotcompare.
Onlylocalpilotgates+CI,notfreshencoderseeds; noautofollow-on/test/lambdasearch.
Below fastfinishrunning entries are historical/superseded.

27Nov LATEST ACTION: user asks larger batches/GPU utilization and how to win.
Speedprofile artifacts/reg_construct_speed_v1 completed38.550114155s; realtrain
throughEMA FP32/1283213ex/s, BF16/5124718, BF16/10244752; FP32/1024OOM.
ChooseBF16/512 (~1.47x throughput,1024<1%faster). Profile is NOT qualityevidence.
Train-only BNrefresh diagnostic16384inputs:0.38763014→0.40226144 NO_GAIN;
doNOTadopt, artifacts/reg_construct_bn_v1 completed27.482880846s.
User timeconstraint remains: one SHORT stage <=1800s authorized by continuation,
no20h/autoseeds. docs/ConstructRegV2_Fast_Finish.md / script
scripts/run_construct_fast_finish.py / root artifacts/reg_construct_fast_finish_v1.
Original1884227parameterbest source, fullnetworkfinetune up to8epochs/patience3,
full627661uniformtrain, BF16batch512, lr3e-5cosine, EMA .999**(actualbatch/128),
fixedFP32/128validation; bestincludesunchangedparent. No BNrefresh/test/seeds.
6testsPASS includingmid-epochreplay/allstates, EMAexposure,BNinputs-only,uniformcoverage;
RuffPASS. GPU0only. No newallocation; diagnosticsandshortstage chargedagainst
originalremaining. Sameplan--resumeonly after processcheck, cumulativecap1800s.
DoNOTedit newlyfrozenlauncher/trainer/config/protocol/tests once launched.
Earlier no-resume constraint continues for OLD60epochuniformfromscratch stage.

27Nov LATEST USER TIME CONSTRAINT: «что получилось? у нас нету 20 часов!».
Do NOT auto-resume uniform campaign or launch long confirmations using the old
19.9h ceiling. That was an allocation cap, not a required duration; user now
rejects such time expenditure. Uniform execution already INTERRUPTED externally
after3535.658186604s (~59min), statusfailed/InterruptedError('stage terminated').
No training processes alive confirmed; no new termination issued, cause unknown.
Checkpoint intact: epoch16/step80750, bestepoch15 validation0.3963405437,
not a completed recipe result; no test. Priorcompleted1.88Mbest0.3876301356 remains.
Parent+uniform charged18303.872894118s (~5.08h), no budget reset. Exact
resume available technically but not authorized under latest time constraint.
Agree a short concrete runtime before any dependent GPU continuation.

27Nov CURRENT: ConstructRegV2 active-duplication campaign COMPLETED NO_GO.
Best seed11 validation0.3876301356 epoch31; stoppedepoch43/patience12.
Malinois0.3818242143; moderate gap+6.94%, weak/strong slightly better.
Parent execution14768.214707514s, receipts verified; no test/confirmation opened.
User«продолжаем делать модельку которая в 2 раза меньше»authorizes ONE uniform
follow-up: docs/ConstructRegV2_Uniform.md; scripts/run_construct_uniform.py;
configs/evaluation/reg_construct_uniform_v1.json; root artifacts/reg_construct_uniform_v1.
Same1884227parameter architecture, freshseed11, active_duplicationFALSE; full627661train,
same60epochprotocol; fixedgo/no-go then23/47onlyifpass. No architecture/dataHPO.
NOnewallocation: cap71631.785292486s from ORIGINAL86400 minusparentelapsed;
old4334.453753458sreserve remains separate. GPU0only. CPU8testsPASS/RuffPASS.
All original frozen inputs unchanged. Newrun profilesonefulluniformepoch,
reservesfull60epochs+2freshfullseeds with30%margin; otherwiseNOT_ADMITTED.
Explicit--resume only on sameplan after process/boot check, no budget reset.
Below26Nov running status is historical and superseded by this entry.

26Nov PLAN EXECUTED A/B; MAIN CONSTRUCTREGV2 CAMPAIGN RUNNING GPU0.
Current execution docs/ConstructRegV2_Execution_2026_11_26.md; campaignprotocol
ConstructRegV2_Campaign.md; root artifacts/reg_construct_campaign_v1.
User«ну делаем»acceptedplaninclSEPARATE24GPUhceiling. Mainnewallocation86400s,
oldremaining4334.453753458sRESERVEDseparately/notadded/notreset. Modelinputs frozen.
A1failedpre-fitmissingseedparent105.47192s; preflight5scharged; A2completed301.40443s.
EMA+median11val0.3983042567/23val0.3982137255; bothstrong~0.8351/0.8353 miss1%own
strongguard => NO_GO, testNOTopened. Both16epochs; CLOSEhead-onlyrouteasplanned.
B2failedsafeonlocusIDsnonunique5.38231s; B3completed6.18111s,sequence/QC/order
metadataalignment, receiptsverified. ActualBroot artifacts/reg_gap_report_v3.
Bdiagnosticspriorfrozenmedianpair: weakOURSbetter0.24752vsMal0.25967; moderate
worse0.37887vs0.34745; strongworse0.83295vs0.77192. Trainprobe2048 ours0.22765
vsMal0.23870, butmoderateTRAINalsooursworse, notpurecapacity/gapexplanation.
C/DnewstagedCNNsource construct_reg_v2.py: actual1884227/3602819parameters,
freshweights/noSVD/noBassetwarmstart; full600construct+insertmask/3stages/RF278/
8regions/3privateheads. Bmotivatedfixedactive-dup BEFOREfirstCprofile:627661unique
train retained+304445activedup=932106presentations/epoch. Changestraineffectivetarget,
validation/testunweighted. RCwholeconstruct includingmask, stochastictrain/2vieweval.
Maintrainer construct_reg_train.py hasfull60epochhorizon,min16/patience12,
AdamW3e-4/wd.01/warmup1ep/cosine/EMA.999/FP32/batch128, periodic250updateatomic
student+EMA+best/optimizer/RNG/ReplayStreamposition. Profile1epSAMEschedule/resume;
CPUinterruptionANDprofile→resumeexacttested.6newCtests+8EMA/median/headtests/RuffPASS.
REALGPU CsmokeBITWISEallstatesPASS; toy4exampleMAEsNOTqualitydata; smokept/npzremoved.
CampaignprofilesBOTHsizesfull1ep, reserves59remainingepochs+2FULLwinnerseeds23/47
with30%margin+600s eval. Onlycost-basedfallback2Mwithsame3seeds, elseNOT_ADMITTED.
No qualityrank/stopat1ep. Mainvaltarget<=0.3780059722+Malcell/stratumguards EACHseed,
onlythenfixedseed11knownpublictesttarget<=0.3419859037+CI+sameguards. No freshholdout
or releaseclaim. No moredatasets/architecture/HPOautomaticallyafterNO_GO.
Coordinator816305,start1861570; child816664,start1862041;
boot4c5f369c-fdfe-40ca-8193-a5cc255659b3. Detachedlaunchrecord JSON/log preserved.
Confirmed main2Mprogress1500updates/192000presentations, epoch0; no fullprofile
qualityresultyet. See execution/status, profiles,admission,trials/*/seed_*/progress,
resume.pt. Verifyboot/PIDbeforeaction; explicit--resume cumulativebudget only.
DO NOTedit frozenmodel/trainer/scripts/tests/docs/parentinputs. AGENT_TASKmutable.
Originaltestchampion0.3611443531preserved. Firstepochprofile/SMOKEnotwinningresults.

26Nov UPDATED WIN PLAN READY / NO newtraininglaunched byplanningrequest.
Userrequestedconcreteplan tobeatMalinois, notanotherautomaticmicroexperiment.
Activeplan docs/Reg_Win_Plan_2026_11_26.md; structuredmanifest configs/evaluation/
reg_win_campaign_v1.json (PLANNED_NOT_LAUNCHED). Earlierfrozenrunsunchanged.
CRITICALsamevaltarget: Malinois0.3818242143 vsourunconfirmed0.3983068361,
need4.1382% furtherownerrorreductionforparity. Test0.3611443531vs0.3454403068,
need4.3484%. Own-baseline0.5%gate ISNOT victoryoverMalinois.
Mainqualitytargets>=1%betterMal:val<=0.3780059722,test<=0.3419859037,
pluspercell<=1%worse/strata<=0.5%worsecomparedMal. Publictestpreviouslyinspected,
newexternalreleasepanelrequiredforindependentclaim; preservefullGosaitrain627661.
Sequence A oneEMAheadstabilitypair(11+23,.999,16epochs,trainmedian,max1200s),
B pairederrorcontributiondiagnostics(max600s), C newConstructRegV2stagedCNN
construct600/fullRC/regionalreadout/privatecellheads targeted<=2M and3.5–4M
(countsUNMEASURED), D full60epoch/earlystoprule+winnerFULLencoderseeds23/47.
Profilesonlycost, noshortschedule-resetqualityranking. Conditionalexistingauthor
64epochceilingcontinuationONLYifneeded, notendlessbaselinecampaign.
E SuRE/PARMnoveltyandassay-separatedpretrainingifdata-limited; F ownteacher
distillationto1M/2M ONLYafteractualteacherwin; no obligatedstudentfirst.
A selfgatesPASSalone DOESNOTopentest, requiremainMalinoisvaltargettoo.
Budgetremaining4757.893528582s,newallocation0. A+Bsubjecttoprofileinthatremaining.
MainC–F proposed24GPUh onGPU0 ONLY, NOTallocated/NOTauthorized/NOTlaunched.
Admissionmustreservefullruns+3encoderseeds+eval+conditionalcosts; ifwon'tfit,
reducecandidatecount/deferE/F, nottruncateprotocolandnotresetspentbudget.
ResearchverifiedGosaiMethods/CODA/humanLegNetprimarysources; newfamilyhypothesis
notguaranteedwinner. PriorSVD/Bassetcompression/CommonContrast/attention/GRU failures
mustnotberebranded/repeated. Useexistingknownmodelsasanchorsno retrainforcharts.

26Nov TRAIN-MEDIAN FINISH COMPLETE: primaryPASS, confirmationNO_GO.
artifacts/reg_median_finish_v1; docs/Reg_Median_Finish_Result.md. Source/outputs
receipts verified; median offsets fittedONLY627661train,foldedEXISTING3biases,
1819506paramsunchanged. Originalrawval0.4005653134; correctedcontrol0.4005775077.
Candidate11val0.3983068361 (~0.564%gain),strong0.8329468717 (~1.186%gain),
weak0.2475167215 (slightlyBETTERoriginal). ALLgates+correctedcontrol+CIpassed.
ConditionalRAWbothheads16epochs fromsameMSsource withshuffle23 thenTRAINmedian:
val0.3989393817 (~0.406%gain),strong0.8391995095 (~0.445%gain),weak0.2487386539
(~0.484%worse, within0.5%guard). ConfirmationFAILmean/strong, so overallNO_GO,
TESTNOTopened. DoNOTpickluckyseed11/promote/repeatseedsuntilpassing/relaxguards.
Exportsparity<1e-6,scaleunchanged, sixCPUtests+Ruffpassed. Currenttestchampion
0.3611443531preserved. Actualstage280.321274787s,remaining4757.893528582s,
newallocation0. No trainingrunningnow; allsources/oldprotocols immutable.
NEXTprespecifiedstabilityrecipe: EMA ONLY existingtrainablemeanheads decay.999,
sameMSencoder/16epochs/rawMAE/LR3e-4/wd.01/cosine/batch128/train-medianfinish.
RunBOTH11and23fromsameMSsource bysameprotocol BEFOREtest; BOTHmustpassunchanged
originalmean/cell/weak/moderate/strong gates andcorrectedcontrol. No testtuning/
seedhunting/addedparameters. Needatomiccurrent/EMA/best/optimizer/RNG/shuffle and
realinterrupt-resumechecks; optionalnegativecontrololdrawmedian resultsfrozen.
EMArecipeNOTimplemented/launchedyet; profilecostFROMactualremaining, nonewhours.

26Nov TRAIN-ONLY MEDIAN FINISH LAUNCHED GPU0.
Userrequestedmaximalcontinuation afteralignmentweak/strongtradeoff. Narrow deterministic
LADinterceptfit: median(y_train-mu_train) percell onALL627661train;foldintoEXISTING
residual.2.bias (3params),TOTAL1819506unchanged. No val/testlabelsfit/no grids/stratabias.
MatchedoriginalsourcegetsSAMEtrainmedianprocedure; candidate mustbeatcorrectedcontrol
andUNCHANGEDoriginalrawmean/strong/weak/cellguards+CIupper<0. Onlythenrefitbothheads
shuffle23fromsameMSsource16epochs, fitNEWtrainmedian; onlyafterconfirmationfixedseed11
knownpublictest. No independentencoderseed/releaseholdoutclaim. No additionaldata.
Code reg_median_finish.py/runner/configreg_median_finish_v1;docs/Reg_Median_Finish.md.
SixCPUtests+Ruffpassed: LADoutlier/mask, foldchangesONLY3existingbiases/scaleunchanged,
strictweak/controlgates, existingheadfitresume. EpochconfirmationCPretained; correction
recomputedatresume deterministically/cumulativebudgetnotreset. TrainfeaturesGPU RAMonly.
Stage artifacts/reg_median_finish_v1,jobcap1000s FROMremaining5038.214803369s,
newallocation0. Coordinator373503,start1250780,
boot4c5f369c-fdfe-40ca-8193-a5cc255659b3. Checkactualexecution/status.json beforeaction.
No newmetric yet; NEVEReditfrozennew/ancestorinputs. Oldtest0.3611443531preserved.

26Nov EXISTING HEAD ALIGNMENT COMPLETE / NO_GO, receipts+candidateSHAverified.
artifacts/reg_head_alignment_v1; docs/Reg_Head_Alignment_Result.md. Both16FULLepochs,
78,464updates each. Residualbest0.3991348484; BOTHexistingheadsbest0.3986014489,
bestepoch2. Original0.4005653134, MSsource0.3991983184. Total1819506unchanged,
encoder+scalefrozen, noaddedheads/features. BothcellsALLbetterthanoriginal.
Strong0.8275587725 vs0.8429480236 (~1.83%gain), butweak0.2514855577 vs0.2475407363
(~1.59%worse, guard0.5%). Mean~0.49%gain, justbelow0.5%gate. NO_GO means doNOT
relaxguards/promote/testbasedonpointgain. ConfirmationNOT_RUN/testNOTopened.
DescriptionsCIboth-source[-0.00291155,-0.00101728], reusedval, no encoderseedclaim.
Three newCPUtests+9resumeregressions passed/Ruff; actualDNAexportparity<3e-6;
atomicper-epoch current+best+opt/RNG/shufflegeneratorcheckpoints intact.
Actualstage254.49259165s (~4.2min), remaining5038.21480337s,newallocation0.
No trainingrunning now. Lastlaunch docs/protocol immutable. Oldtestbest0.3611443531
preserved, not directlycomparableto0.398601validation. Meaningfulnextissue is
weak/strongbalance afternewrepr+headalignment, not blindlymorefrozenheadcapacity.
DoNOTchange oldgates/epochselectionafterviewingresults; anynextrecipe NEWbounded
stage/train-onlyfitting/profile/confirmationbeforetest, no automaticnewhours.

26Nov MULTISOURCE COMPLETE + EXISTING HEAD ALIGNMENT LAUNCHED.
Recovery receipts and ALL16outputhashesverified. FULL29,430pre+19,620targetupdates
EACH arm completed,4epochs/2,510,644targetpresentations perarm. MSbestval0.3991983184
vsoriginal0.4005653134 (+0.3413%), control0.4020455974 (+0.7082%). All3cellsbetter
thanoriginal. Strong0.8384048644 vs0.8429480236 (+0.5390%); misses0.5%mean/1%strong
practicalgates => NO_GO/confirmationNOT_RUN/testNOTopened. Beststep9812 (~2epochs),
final0.39926812. Postprephaseinitial0.42834535 recoversinGosaitarget. No falseclaim
newdatauseless or victory. Oldtestchampion0.3611443531preserved.
Stagecost4496.05999s,remaining5292.70740s,newallocation0. NOextra3hallocated.
Newuser explicitlycontinued. Narrow NEW alignmentcheck ofexistingtwoMEANheads on
NEWmultisourceencoder, notanotherheadextension: reg_head_alignment.py/runner/config
reg_head_alignment_v1. Residual-onlycontrol56835trainable vsboth-existing78292,
same1819506total/frozenencoder+scale,16fullcachedfeatureepochs/rawMAE/LR3e-4,
sourcefixedcandidate952a4230... fromMSrecovery. Source/step0eligible; unchangedgates,
conditionalshuffle23andONLYthenfixedseed11knownpublictest. No releaseholdoutclaim.
Features ephemeralGPURAMonly. Epochatomiccurrent/best/opt/RNG/shufflegenerator
checkpoints; explicit--resumeonSAMEplan/cumulativebudget. Source/CUDAexportparity
andweightfreeze checks;3newCPUtests +9resume regressions PASS,Ruffpassed.
Stage artifacts/reg_head_alignment_v1,wholejobcap1600s FROMremaining5292.7074s,
profile admitscompletepair+confirmationwithoutcutting16epochs. Sourcesimmutable.
CoordinatorPID308982,start994164,boot4c5f369c-fdfe-40ca-8193-a5cc255659b3.
Verifyactualstatus execution/status.json/admission.json/branchprogress/report.
DoNOTedit frozennew orancestorinputs; AGENT_TASKmutable. No successclaimuntildone.

25Nov RECOVERY IMPLEMENTED + LAUNCHED GPU0 / CHECKPOINT VERIFIED.
User authorized checkpointrepair+retry. NEWstage artifacts/reg_multisource_recovery_v1,
runner scripts/run_reg_multisource_recovery.py; newlearner reg_multisource_resume.py,
config reg_multisource_recovery_v1.json, docs/Reg_Multisource_Recovery.md.
Inherited9788.76738s fromfailed3hstage, newallocation0; separate758.01298notused.
SAME29,430pre+19,620targetupdates/arm andsamequalitygates/conditionalfullseed23.
17CPUtests passed incl stochasticDropout+AdamW+Python/NumPy/TorchRNG, grouped/
weightedorder/boundaries, fullmodelbothphaseinterrupt/resume. Ruffpassed.
ACTUALGPU recovery checks: controlpretraininterruption andmultisourcetarget
interruption; all finalEMA/student/beststates BITWISEequal reference onGPU0.
SmokemetricsNOTscientificresults; smokeweightsremoved. FreshprofilePASS9076.51s
withconditionalconfirmation and180sextraIOreserve vs9724.22availableafterprepare.
Maintrainrunning; FIRSTcompletecheckpoint exists atcontrol300updates/100cycles.
Atomiccheckpoint each100precycles/300updates,250targetsteps+validation/final.
Savesmodel/allauxheads/optimizer/EMA/beststate/bestpredictions/RNG+streampositions.
Loaderreplay storesgeneratorstateatSTART oftraversal + consumedbatches; restores
GLOBALRNGafterreplay; no workers/stochasticcollate. ResumeexactfromLASTsavedstate,
unsavedtailrepeats; crosshardwareCUDAbitwiseidentitynotpromised.
SeparatepreparejobRECEIPTED; traincanresume via explicit --resume onSAMEplan,
cumulativejob/stagebudgetcharged inclpriorattempts, no freshbudget/reset.
CoordinatorPID119830,start197606; trainchild122254,start200722;
bootb2faa0ba-5239-4cfd-96c0-a99b2c9dfaec. Checkboot/PIDbeforeaction.
Authoritativestatus execution/status.json; branchpretrain_progress.json,pretrain_resume.pt;
branch target/progress.json,target/resume.pt. Do notedit frozeninputs/ancestors.
No newqualitymetric yet/no test/release. Originalchampiontest0.3611443531preserved.

25Nov MULTISOURCE INTERRUPTED / NOT RUNNING / NO quality result.
Audit artifacts/reg_multisource_interruption_v1/report.json. Stage failed after
1011.23262s (~16m51s), InterruptedError('stage terminated') from SIGTERM. Initiator
unknown. Systemboot changed db970b72... -> b2faa0ba-5239-4cfd-96c0-a99b2c9dfaec;
old coordinator205169/child205251 absent. Do not claim stillrunning/finished.
Lastpersisted control pretrain21000updates/29430; no mainpretrainedcheckpoint,
no targettraining/fullvalidation, multisource notstarted; smoke metricsNOTresults.
No exactresume supported; lost pretraining cannot be recoveredfromprogressJSON.
Allocated10800/spent1011.23262/remaining9788.76738s. Prior758.01298 remainsseparate.
No automaticrestart/reset; preserve failedstage. Recovery needs actualperiodic
model+optimizer+RNG+loaderstates and a new boundedstage, not an implicitresume.
Previousbesttest0.3611443531 and previousSHARPRvalidation0.3996679153 unchanged;
no test opened by interruptedstudy. Frozeninputs/oldruns mustnotbeedited.

25Nov FULL MULTISOURCE LAUNCHED GPU0 / NEW3hAUTHORIZED.
User «продолжаем максимально» answered explicit3hGPU0proposal. NEWallocation10800s,
prior758.01298s RESERVEDseparately (notadded/notspent/reset). docs/Reg_Multisource_Full_Run.md.
Stage artifacts/reg_multisource_full_v1; launcher scripts/run_reg_multisource_full.py;
config reg_multisource_full_v1.json. Sourceengine/profileimmutable; separate newwrapper
reg_multisource_launch.py adds budgetledger, REALintegration smoke andoutputinventory.
TENCPUtests/Ruffpassed. ActualGPU smoke BOTHarms6preupdates+3targetupdates, encoder
changed/scaleheadunchanged/exportdifference<1e-6; ALLsmokeweightsremoved, NOTqualityevidence.
FreshadmissionPASS; projectedpair+confirmation8429.35s(~2h20m), no horizoncut.
Mainrun29,430preupdates+19,620targetupdates PERarm,4FULLGosaitargetepochs, same
initialbest1819506params. Controlthenmultisource sequentialGPU0; conditionalFULL
seed23 confirmation onlyaftermean/control/cell/activitygates. Sharedsourceweights,
notindependentfreshinitialization. NOautomatictest/publication/extraHPO/retries.
Currentphase development; targetqualitynumbersNOTavailableuntilprephasefinishes.
CoordinatorPID205169,start777733; childPID205251,start778165;
bootdb970b72-3aa5-49d5-927e-2483afd161d7. Detachedprocess, launchrecord
artifacts/reg_multisource_full_v1.launch.json; boot/PIDcheckbeforeanyaction.
Authoritativestatus execution/status.json; top progress.json phase; branch
pretrain_progress.json cycles/updates; branch target/progress.json validation.
Stageelapsed mayupdateonlyatjobcompletion: usecurrenttime-started_unix forlivewall.
Completion report.json + outputs_manifest.json thenverifyreceipts ANDmanifestentries.
DoNOTedit frozennew/ancestorcode,config,tests/docswhilerunning; AGENT_TASKmutable.
Oldbesttest0.3611443531preserved. Do notquote smokevalidation asfullrunresult.

25Nov MULTISOURCE IMPLEMENTED / PROFILE COMPLETE, longtrainingNOT_RUN.
Protocol docs/Reg_Multisource_Training.md; result docs/Reg_Multisource_Profile_Result.md.
Code reg_multisource.py, CLI scripts/run_reg_multisource.py, configreg_multisource_v1.
Sharedencoder+SEPARATE Gosai3/SHARPR4/lenti3heads, train-onlysource normalization,
maskedcontextmacroHuber, sourcebalancedroundrobin, physicalorientations preserved.
Control3Gosaiupdates/cycle vsjointoneeachsource, MATCHEDupdatecount notGosaiexposure.
Warmstartoriginalbest1819506;2largestloadertraversals=9810cycles=29430preupdates,
then4FULLGosaiepochs=19620updates EACH; conditionalFULLseed23cycleconfirmation.
No independentinitializationclaim; developmentvalidationonly, noautomatic test.
EightCPUtests/Ruffpassed; sharedencoder/taskheadgradients, maskedNaNtargets,
no horizoncut, unchangedtargetheads/exportparity verified. LongcycleNOTexecuted.
Profile artifacts/reg_multisource_profile_v1 completed; admissionINSUFFICIENT_BUDGET.
Measured Gosai0.04603s/update,SHARPR0.03405,lenti0.03849,target0.03983,val8.31s.
Projectedpair+maxconfirmation+reserve8648.86s(~2h24m). ProposedNEWcap3hGPU0,
NOTallocated/NOTauthorized asnewbudget. Actualprofilecost19.98717s;
oldremaining758.01298s (~12.6min),newallocation0. No automaticretry/reset.
For futurefullrun useNEWstage andexplicitbudgetledger; immutableprofile/config
mustNOTbeedited. CLIdevelopment refusesinsufficientbudget; trainingAPIready,
no silent 1epochdowngrade. Currentbesttest0.3611443531preserved,nonewqualitymetric.

24Nov FULL TARGET FINETUNE COMPLETE / NO_GO: artifacts/reg_endtoend_v1.
Paired full-mean-path training actually finished: 1epoch/4905updates/627661examples
EACH arm, same source recipes/seed11; allencoder+bothmeanheads trainable.
Bestvalidation none0.4005051438, SHARPR0.3996679153 vsoriginal0.4005653134.
SHARPRgain0.2240%source/0.2090%matchedfine-tune, all3cells betterthansource.
StrongMAE0.84242001 vs0.84294802 (gain0.0626%); below0.5%mean/1%strong gates.
Bothbeststep2453; full-epochfinal none0.40060402/sharpr0.39983968 (worsebest).
DescriptivegroupbootstrapSHARPR-source[-0.00131227,-0.00049025], matchednone
[-0.00123553,-0.00047533], reusedvalidation/selectedcheckpoints, no seedclaim.
ConfirmationNOT_RUN/testNOTopened; currentbesttest0.3611443531/1819506preserved.
Encoderstemupdates verified; scaleweightsunchanged; exportdifference<1.5e-6.
SevenrelevantCPUtests/Ruffpassed. Docs/Reg_Endtoend_Execution.md has full result.
Stageelapsed482.84929s; inheritedremaining778.00015s/newallocation0. No automatic
retry/newhours. This shortwarmstartstage is NOT fromscratch/broadpretraining;
smallpositive transfer signal, insufficientpracticalgain, not Malinoisvictory.
Nextbroadrepresentationrecipe needsboundedprotocol/computeprofile beforelaunch;
stop tinyfrozenhead expansions and do not infer longertrainingmustimprove.

24Nov FULL TARGET FINETUNE LAUNCHED / GPU0: artifacts/reg_endtoend_v1.
User authorized testing missing full-target phase after SHARPR. Two fixed starts:
sharpr_transfer_v1/none/candidate.pt and sharpr/candidate.pt. All encoder + original
mean head + residual head trainable; total1819506/trainable1798049, scale-head
weights frozen, primary dropout OFF with gradient graph enabled. RawMAE, same
AdamW/cosine/EMA recipe, full627661Gosai train,58811validation. Cost-only profile
admits common1or2FULLepochs incl conditional shuffle23 confirmation/test reserve.
No source/test selection changes; oldbesttest0.3611443531preserved. Practical
mean/cell/activity gates plus paired-control margin for SHARPR. Short warm-start
fine-tune, not broad pretraining or full fresh training. Two newCPUtests andRuff
passed; stem/head gradients and frozen scale weights explicitly checked.
Inheritedremaining1260.84944s/newallocation0, wholejobhardcap1200s; no retry/reset.
Runner scripts/run_reg_endtoend.py; docs/Reg_Endtoend_Finish.md; immutable stage
plan/status/log in artifacts/reg_endtoend_v1. CoordinatorPID1547918, child1548685,
childstarttoken2325724, boot359208b8-f713-4f13-9165-70b61cc2f205. Check actual status
and admission.json for allocated horizon; don't infer success from running state.

24Nov MULTIDEPTH COMPLETE / NO_GO, receiptsverified. Full16epochseach/78464updates,
seed11, sharedfrozenbestencoder. Best NEW finalmean0.40076918(epoch5), multidepth
0.40064206(epoch6), bothworse thansource0.40056531. Selectedepoch0both; CI[0,0]
means SAME selectedsourcepredictions, not equality of alltrainedheads.
No source/active/controlpromotion, confirmationNOT_RUN/testNOTopened.
Newheadonlyweights cannot be advertised asnewchampion. Besttest0.3611443531/
1819506params preserved. ActualpeakCUDAallocation12370974720bytes(~11.52GiB),
featurecacheGPU RAMonly, no trainactivationsstoredondisk.4newtests/Ruffpassed;
exportsourceparityverified. Protocols/source immutable; no automaticretry/reset.
Stagecost187.13540s(~3.1min), inheritedremaining1260.84944s,newallocation0.
Stopfrozenheadexpansion perprotocol. This rejects thisprobe, not everyarchitecture.
Nextmissing BIG training phase: functionalpretraining followed byFULLtargetGosai
encoder+readouttraining, compared withsame targetrecipe withoutauxpretraining.
SHARPRpilot onlyfrozeencoder/refithead, not that phase. Need profiledbudget before
newlongruns; no newtraining launched afterthis result.

24Nov MULTIDEPTH PROBE LAUNCHED GPU0: artifacts/reg_multidepth_v1.
Entry scripts/run_reg_multidepth.py; learner reg_multidepth.py; config
configs/evaluation/reg_multidepth_v1.json; docs/Reg_Multidepth_Execution.md.
FournewCPUtests passed,Ruffpassed. Bestsource1819506frozen/eval;4relativebins
maskedMEAN atblocks2,5,9. Controlfinal576→192→3(total1930869) vsmulti1728→64→3
(total1930357); zeroresidual preservesinitialmu/scale. NoextraCNN pass perforward.
SharedGPUfeaturebank~4.7GB,train-onlymean/std,notrainfeaturediskcache.
RawMAE/FP32/AdamW3e-4/wd.01/cosine/clip1/batch128,common<=16epochs setbytiming
BEFOREfits; source/step0eligible. Mean/activity/cell/CIgates andconditionalheadseed23,
thenonlyfixedseed11winnerknownpublictest. No newdata/encoderupdates inthisprobe.
Wholejobhardcap800s, inheritedremaining1447.98484s fromSHARPR,newallocation0.
Authoritativestatus artifacts/reg_multidepth_v1/execution/status.json;
progress.json andbranchprogress files. Sourcesimmutable aftersnapshot, no retry/reset.
If NO_GO stopfrozenreadout additions; nextlargephase needsprofiledbudget for
newrepresentations/fulltargettraining. Originalbesttest0.36114435preserved.

24Nov nextstrategyv3 READY, no newtraininglaunched inthisreview.
docs/Reg_Multidepth_Next.md; CPUdiagnostic artifacts/reg_next_strategy_v3/transfer_diagnostic.json.
SHARPRencoderweightL2changed~0.3995%,Gosaicontrol~0.2778%; thisdoesNOTprove
featurequality or thatlargerLR/longertrainwillhelp. Pilot frozeencoder afteraux;
fulltargetend-to-endfine-tune and broadfromscratchfunctionalpretraining untested.
Nextcheaparchitecturaltest: sourcebestfrozen; maskedMEAN4bins atblocks2,5,9.
Control finalonly576→192→3 (111363params),candidate3depths1728→64→3(110851),
total1930869vs1930357; samezeroresidual/targettraining. Nearmatchedheadbudget.
This is NEW intermediatesignal test; prior576ATTENTIONfinalprobe notthesame.
Train-onlystats,sourceweightfreeze,padding/exportparity,fullGosai,16epochsseed11,
cost-onlyprofilebeforefits; wholecap800s FROMactualremaining1447.98484s,notnewhours.
NoStagePlan launchedyet. Mean/cell/activity/CIgates+conditionalheadseed23/publictest.
Ifnousefulreadout, stopfrozenheadexpansion; nextBIG recipe isfunctionalpretrain
thenfullGosaiend-to-endtraining (not justheadrefit), withsame-corpuscontrols and
separateprofiledbudget. Distillationoptional,notonlysolution; no successpromised.

24Nov SHARPR TRANSFER PILOT COMPLETE / NO_GO, receiptsverified.
artifacts/sharpr_transfer_v1/comparison.json. Samebestsource val0.4005653134;
extraGosai representationcontrol0.4024711958; SHARPRtransfer0.4001867102.
SHARPRpointgain~0.0945% vsoriginal,~0.568% vsextraGosaicontrol, all3cellsbetter
thansource; strongMAE0.8418324vs0.8429480 (~0.132%gain), below1%activityguard.
Sourcegain below0.5%primarygate, so confirmationNOT_RUN/testNOTopened.
Do not call this a demonstratedqualityadvance or claimnewdatauseless: this was
onewarmstartsequentialpilot, not fullmulti-sourcefromscratchpretraining.
Bothrepresentationarms4712updates; eachreadout16epochs/78464updates.
CurrentbestTEST model remains1819506params,MAE0.3611443531. SmallSHARPRvalidation
gain nottested, do not replacechampion or mixitwithtestnumbers.
Whole stage736.90166s (~12.3min), inheritedremaining1447.98484s,newallocation0.
SHARPRsource/importer/data provenancecomplete; all data remainignoredLOCAL_USE.
No additionaltraining launched bythisstatus request.

24Nov NEW SOURCE IMPLEMENTED + TRANSFER PILOT RUNNING: docs/Reg_SHARPR_Transfer.md.
SHARPR authorcounts/design ZIP26,414,463bytes SHA5dfd1d3750a3d4bdec2b505a25613ae377ceb45de2f3618de37be95bdabff903;
no applicationcode/weights imported. SourceLOCAL_USE; attribution/registry added,
notCCBYasserted; publicGEOpolicy withsubmitterrights noted. Alltablesgitignored.
Prepared data/processed/sharpr_v1: train301503constructrows,298319canonicalDNA,
13196locuscomponents,1078150observedtargets(K562/HepG2×minP/SV40P). Targetmean2rep
log2RNA/DNA,PC1,TRAIN-QC-onlydepthnormalizers,DNA>=20,RNAzeros retained.
183missingtiles NOTfabricated; sourceNexamples failedQC. Overlap/parent/exactRC
groups andcross-lengthcontainment audited vsGosaiheldmetadata,no activitycolumns.
5639canonicaltrainconstructscontainedinrawGosaitrain;292680newbyexactcriterion,
NOT292k independentnewloci. PreparedauxDataSHA695bf88cc7c9d1bf48e2132ce2201e03f480c2e81ea316af29528a13ee325c6f.
Pilot artifacts/sharpr_transfer_v1 PID1218166/start1947902/boot359208b8.
Learner reg_functional_transfer.py,entry scripts/run_sharpr_transfer.py;
config configs/evaluation/sharpr_transfer_v1.json; sourcesimmutable afterlaunch.
Eighttests/Ruff passed; sourceZIP hash anddata/importerhash verified.
ProfilePASS:2fullauxepochs=4712pretrainupdates;16Gosaireadoutepochseach.
ArmsNONE(noencoderupdates),GOSAI(extraencoderupdates),SHARPR(newtask); matchedB/C
updates butdifferentcontexts/length/target tasks. AuxencoderLR3e-6/head3e-4,
normalizedHuber,FP32; then encoderfrozen/existingresidualhead rawMAErefit3e-4.
Samebestsourcewarmstart; NOT broadfromscratchpretraining. Deploy1819506unchanged.
GPU0only,inherits2184.88650s,newallocation0,wholejobcap1800. Timingforecast1734s
includingconditionalwinnerseed23 andfixedseed11test; no automaticretry/reset.
selectionmean/activity/controlgates; preservebesttest0.3611443531 regardless.
Study journal artifacts/sharpr_transfer_v1/execution/status.json authoritative;
currentphase progress.json, branchpretrain/readoutprogress files. No successclaimyet.

24Nov DATA/ARCHITECTURE STRATEGY RESET: docs/Reg_Data_and_Architecture_Reset.md,
configs/data/regulatory_sources_v2.json. Distillation NOT sole/mandatory nextpath.
Sahu/SuRE were roadmaponly, notimported. ExistinglentiMPRA latejointNO_GO didNOT
test broadfunctionalpretraining thenGosaifinetuning. Plan to audit/integrate real
humanfunctional sources and trainencoder, not moreheads onthe SAME frozen144features.
New source metadata receipts artifacts/reg_source_audit_v2: Zenodo5101420Sahu
and8219231Agarwal declareCCBY4;15297965Siraj and10698014Gosai declareCCBYNC4.
No bulkarchives/modelweights downloaded, only smallJSONmetadata; no newGPUtrain.
SuRE/PARM GSE128325/GSE301246: quantitativefragments, muchofinitialPARM isSuREsubset,
dedupsharedorigin; support variable88–600bplengths. SHARPRGSE71279: measured145bptiles,
~487ktiles from15720parents, inferred4.6MnucleotidesNOTindependentlabelledDNA.
Sahu processedarchive3.49GB includesmodels+data; classificationRNA-selectedvsinput
not interchangeable withGosailog2FC. Siraj2026matchesall3cells butUKBB/GTEXoverlap
withGosai likely; countnovelty/lineages/BBJ beforeclaimingnewtrain. Gosai measured
syntheticlibrary usefulcandidate too, NOT teacherprediction columns.
Architecture hypotheses: multi-depth feature readout, smallassaycontext adapters,
construct/lengthawareinputs. Isolate architecture anddata effects before combining.
Catalog marksALL newexpansionsnottrainingready untilterms/novelty/quality/purge.
Inheritedremaining2184.8865s unchanged; broadpretrain budget not yetprofiled/allocated.

24Nov activitycorrector COMPLETE / NO_GO, receiptsverified. Wholejob195.16197s,
inheritedremaining2184.88650s,newallocation0. Full16epochseach,78464updates and
10042576trainingpresentations perhead. Bestnew plainvalMAE0.40057619(epoch13),
bestnewgated0.40058875(epoch3), bothworse thansource0.40056531; selectedepoch0both.
Atbestnew checkpoints strongMAE plain0.84341037/gated0.84313597 vs source0.84294803:
no active-quality gain. Bootstrap[0,0] describes IDENTICAL selectedstep0 predictions,
not equivalence of alltrainedheads. Gateclassification diagnostics in branchreport
also describe SELECTED step0 prior, not finaltrained gate classificationquality.
Confirmation NOT_RUN/testNOTopened. Sourcebest1819506params/testMAE0.3611443531
preserved; no newmodeladvancement. No furtherautomaticarchitecturesearchlaunched.
Code/tests implemented;6CPUtests/Ruffpassed; realDNAexportdiff0 forselectedheads.
Sources nowimmutable. Details artifacts/reg_activity_corrector_v1/comparison.json.
Next planned diagnostic, if continued: intermediate frozenencoderfeatures; do not
keep adding readoutheads to the SAME144features without a new source of information.

24Nov activitycorrector study LAUNCHED GPU0 artifacts/reg_activity_corrector_v1.
Entry scripts/run_reg_activity_corrector.py; learner reg_activity_corrector.py;
config configs/evaluation/reg_activity_corrector_v1.json; execution protocol
docs/Reg_Activity_Corrector_Execution.md. Six CPUtests passed,Ruffpassed.
Oneworker shares ephemeralGPU frozenfeatures; source best1819506 fullyfrozen.
147inputfeatures=144summary+3sourcepredictions,normalizer/priorTRAINonly.
Plain19331newparams,total1838837; gated19334,total1838840. Inference labelsnotaccepted.
RawMAE vs rawMAE+.05BCE(activity>=2); initialexpertszero andgatepriortrainonly.
Same primaryshuffle/batches; costprofile fixes common<=16epochs beforefits.
WinnerchosenbybestmeanMAE thenactivity/cell/CIguards; no posthoc subgroup epochpick.
Conditional newheadseed23confirmation, thenonlyfixedseed11winnerknownpublictest.
Inherited2380.04847s remaining,newallocation0; entirejob hardcap800s. No retry/reset.
Sources immutable; parentbesttestMAE0.36114435preserved. No trainfeaturediskfiles.
Authoritativestatus artifacts/reg_activity_corrector_v1/execution/status.json;
phase artifacts/reg_activity_corrector_v1/progress.json andbranchprogressJSON.

24Nov NEXT-STRATEGY v2 REVIEW COMPLETE; no new training launched inthisreview.
See docs/Reg_Activity_Aware_Next.md. UpdatedCURRENT best validation diagnosis:
artifacts/reg_next_strategy_v2/current_validation_gap.json (savedalignedpredictions,
no testreads). Sourcebestval0.4005653 vsMalinois0.3818242. Weakmaxy<.5:
own0.2475407 BETTERthanMalinois0.2596728; moderate .3802069vs.3474470;
strong>=2 .8429480vs.7719151. Old77%moderategap claim applies OLD model only.
Improvedsummaryhead tradedstrongMAE(previous.8078385→.8429480) forweak/moderate;
not all activityslices improved despiteallcell overalltestimprovement.
Newbest affineOOFcalibration .4005653→.4005031, minimalreserve.
Firstproposedhypothesis: frozenbest + learnedactivitygate*smallcorrectionexpert,
features144summary+3mu; plain19331newparams vs gated19334 (total1838840).
Gate atinfer usesfeatures/predictionsonly, never trueactivity; rawMAE+0.05gateBCE,
fixedactive>=2labels trainonly. Proposedprofiledbounded800s FROM actualremaining
2380.04847s, not newhours; no StagePlanlaunchedyet. Fullprotocol includes
weak/strong/overall/cellguards, matchedplaincontrol,seedconfirmation/testdiscipline.
Alternatives rankedaftergate: intermediatefrozenfeatures, then separate taskmatched
teacher distillation (train-only teacher outputs,never experimentaltruth).

24Nov selectivefinish COMPLETE / NO_GO, receiptsverified. Both19620updates,
4epochs. Controlbest remainsstep0val0.40056531326. Tailbest0.40044547297,
only~0.0299%gain vs source (below0.5%gate); locusCI deltaMAE
[-0.00027138,+0.00003474] crosses0. No convincing improvement underthisrecipe.
Confirmation NOT_RUN because seed11selection failed, testNOTopened.
BestOWN testmodel remains summaryreadout1819506params,MAE0.3611443531;
PublishedMalinois0.3454403068 stillbetter. Do not replacebestwithtailartifact.
Stagecost1031.73084s (~17.2min), inheritedremaining2380.04847s,newallocation0.
Artifacts reg_selective_finish_v1/{selection,comparison}.json authoritative.
This rules out this lowLR4epoch tailfinish as demonstratedadvance, not every
architecture or unfreezing recipe. No new training launched by status request.

24Nov selective finish study LAUNCHED GPU0, artifacts/reg_selective_finish_v1.
Coordinator PID132604/start497788/BOOT359208b8-f713-4f13-9165-70b61cc2f205;
older boot4252105d is obsolete. Profile completed, control nowtraining.
Profile fixed4epochs/19620updates perbranch, fullvalevery1227steps.
Measuredcost forecast616scontrol/810stail; withconditionalconfirmation~2446s.
Controlsourceval0.40056531326 agreeswithbest0.40056531336; first2454updates
noimprovement yet. Theseareinterimobservations,notfinalNO_GO.
New learner reg_selective_finish.py; protocol docs/Reg_Selective_Finish.md;
config configs/evaluation/reg_selective_finish_v1.json. Frozeninputs: do not edit.
Samebestsource summarycheckpoint1819506params; control56,835trainable(newheadLR3e-5)
vs tail482,518trainable(last2encoderblocks+pool/combineLR1e-6 andsameheadLR).
FP32,rawMAE,EMA.999,primaryeval/dropoutoffbothmodes,AdamWwd.01/cosine/clip1.
Five CPUforward/gradient/mask/selectiontests passed, Ruffpassed.
GPU0only,3411.779306s inheritedactualremaining,newallocation0. Conditionalwinner
confirmation orderseed23,thenonlyfixedseed11winnerknownpublictest; no forcepromotion.
Selection may advancecontrolifuseful; tailrequires>=.5%gain vscontrolANDsource,
cellguards/groupCIs. NoGOherepreservesbesttestMAE0.36114435/sourcecheckpoint.
NOTE protocol wording scaleoutputpreserved means INITIAL parity: scaleheadweights
arefrozen, but tail encoderupdatescan alter scaleoutputs; no Brierclaim/calibration.
Authoritativeprogress artifacts/reg_selective_finish_v1/execution/status.json,
branchprogressJSON. Do not duplicate coordinator/resetjobcaps.

24Nov NEW BEST OWN TEST MODEL CONFIRMED: docs/Reg_Readout_Result.md.
Checkpoint artifacts/reg_readout_probe_v1/summary/candidate.pt SHA469dbdf1782d2c2d1874272786487bf34b9ea2c7264a078e50b7598be66f5105.
FrozenExpanded+summaryresidualMLP144→384→3,1819506params,56835newparams.
Val headseed11=0.4005653134,headseed23=0.4007577883 vsfixedsource0.4085692769;
same frozenencoder, NOT two independentencoderseeds. Single fixedseed11test:
MAE0.3611443531 vsfixedsource0.3706455420, gain2.5634%,all3cells improved;
Malinois0.3454403068, stillbehind,2.257xsmaller. ~37.7%previousgapclosed,
4.35%furtherownMAEreduction needed. Knownpublictest62582rows,notfreshholdout.
Confirmationstage COMPLETED receiptsverified; no testseed23/no testselection.
Evidence artifacts/reg_readout_evidence_v1/report.json normalizes MAE names:
legacy pairedhelper brier/minimol_brier fields here are MAE, NOT Brier results.
SourcepairedgroupCI95 deltaMAE[-.01118,-.00790]; MalinoisgapstillpositiveCI.
Allnewdiagnostic/readout/gatetests passed;Ruffpassed;trainfeaturesGPU RAMonly.
No data/weights published. Stagebudgetremaining3411.77931s,newallocation0.
Primary bins-bottleneck hypothesis staysNO_GO; useful summarycontrolwassecondary
finding confirmedseparately. Do not discard improvedsummarybecausebinsfailed.
No more trainings launched afterthis result; maintain this checkpoint asbest.

24Nov F2 frozen readout probe COMPLETE, receiptsverified, spent~171.34s.
Primary positionalbottleneck hypothesis NO_GO: bins576headval0.40131718,
summary144CONTROLval0.40056531 (1.959% better thaninitial0.40856928), allcellsbetter.
Do not call this a positionalarchitecture win. Summaryhead1819506totalparams,
frozenencoder,56835newparams, bestepoch13. RealDNAexport maxdiff4.77e-7.
Secondary useful summaryheadfinding now in boundedconfirmation:
artifacts/reg_readout_confirmation_v1; see docs/Reg_Readout_Confirmation.md.
Samefixedencoder, newhead/shuffleseed23,16epochs,400scap, newbudget0,
inheritedremaining3575.17625s. If bothheadseeds qualify>=0.5%sourcegain andcellguard,
onlyFIXEDseed11summary goes to ONE knownpublictest (300scap), alongsidefrozen
source reference and existingpublishedMalinois predictions. Never testseed23/select
bettertestseed. Validation reused; sharedencoder means not full-model2seedclaim.
Five diagnostic/readout/gate tests passed; new sources immutable after launch.

24Nov validation gap diagnostic COMPLETE, receiptsverified:
artifacts/reg_validation_gap_v1/report.json. Same58811validation ownMAE0.40856928,
publishedMalinois0.38182421; gap0.02674506. Groupcrossfit affine forBOTH:
own0.40302606,Malinois0.37769901;95%ofrawgapremains. ~77.4%gap arises from
maxactivity[0.5,2); weak<0.5nearparity. All3cells behind; no testlabelsread.
F2 information probe now RUNNING artifacts/reg_readout_probe_v1, GPU0only,
newbudget0,inheritsremainingafterdiagnostic, hardcap900s wholeprobe.
Protocol docs/Reg_Readout_Probe.md; sources immutable aftersnapshot.
Completely frozenencoder/eval; residual summary144→384→3(control) versus
positionalbins576→96→3(candidate), near-matched heads56835/55683params,
lastlayerszero preserveinitialpredictions, originalHPOinitialization.
16epochseach,batch128,seed11,sameprimaryorder,rawMAE,AdamW3e-4/wd.01/cosine,
fullvaleach epoch; step0canwin. Features ephemeralGPU RAM,no trainfeaturefiles.
FournewCPUtests passed (2gap+2readout), Ruffpassed. FullDNAforward/exportchecked
againstfeaturecachedpredictions afterfit. Test/seed23/longencoderfitnotautomatic.

23Nov F1 COMPLETE / NO_GO, receipts verified. artifacts/reg_functional_v1/comparison.json.
Bothbranches19620updates,2510644primarypresentations; joint627840auxpresentations.
Neither continuation improved initialization: BOTH selected step0 MAE0.40856927694.
Best NEW control checkpoint0.40924637484; best NEW joint0.40892703183.
Final control0.41026520222, joint0.40957822696. Do not report the identical selected
scores or bootstrap[0,0] as equivalence of trained models: both selected SAME prior.
No improvement under this warm-start joint recipe; no general verdict against all
MPRA pretraining. GPU0 spent~1971.57s totalstage; inheritedremaining3764.49835s,
no budgetreset. No testopened, no pairedseed23; originalbest retained.
Next planned F2 starts with validation gap/bias/cell diagnostic vsMalinois before
any further training; current status request did not launch F2.

23Nov F1 implemented/tested and LAUNCHED onGPU0: artifacts/reg_functional_v1.
Coordinator PID935745/start2847223/boot4252105d. Ten CPUtests passed (5new+5Expanded),
Ruff passed. Frozen new learner reg_joint_functional.py, config reg_functional_v1.json,
entrypoint scripts/run_reg_functional.py. Stage inherits HPOremaining5736.06698s;
zero newly allocated hours. Profile completed13.85s; fixed19620primaryupdates EACH,
four Gosai passes, validation every1227steps, FP32full58811rows; trainbf16.
Control first, thenjoint: coefficient0.25 normalizedauxHuber,32aux per128primary,
separateauxheads for3contexts, balancedauxsampling and isolateddropoutRNG.
Joint deployment stays1762671params. SameinitialHPOEMA, sameprimaryseed11/order,
newoptimizers and sameLRcosine. Sourcevalidationparity checked ineach fit.
Current journal artifacts/reg_functional_v1/execution/status.json authoritative.
Do not edit frozen inputs or launch duplicate runs. Profile forecast~1212scontrol,
1510sjoint; cap2400seach. Compare validation only; pairedseed23/test notautomatic.
Existing data/weights ignoredbygit, no newrawsources downloaded or published.

23Nov next-strategy review COMPLETE; no new training launched in this review.
Current next protocol: docs/Reg_Functional_Data_Next.md. HPO is COMPLETED/NO_GO:
best full-validation MAE0.40856927694 vs0.40919359605 (+0.153%, below0.5%gate),
no confirmation/test. Best test-confirmed own model remains ExpandedReg1.762671M,
testMAE0.3706160079 vs publishedMalinois0.3454403068 (~6.79% reduction still needed).
Existing lentiMPRA train novelty audited:310169 physical measuredrows,
144902 canonical uniqueDNA,144827 not inGosaitrain; preparedparquetSHA verified.
Audit artifacts/reg_next_strategy_v1/auxiliary_data_audit.json; no testlabelsread.
Priority hypothesis: sameExpandedencoder + separateassay/cellauxheads, matched
Gosai-only continuation vs Gosai+lentiMPRA. Preserve measured orientation labels.
Expanded-data gains must not be called same-data architecture superiority.
No guaranteed gain: updatedReddy2024preprint reports up to2% inlarge-datasetsetting.
F1/F2 protocol includes equalprimaryupdates, provenanceguards, validationgates,
GPU0only and inheritedactualHPOremaining budget (last5736.06698s), no budgetreset.
Read current protocol before interpreting historical LAUNCHED entries below.


23Nov user explicitly proposes tuning ExpandedReg, the current best architecture.
NEW SEPARATE HPO STUDY LAUNCHED GPU0 artifacts/expanded_hpo_v1, PID429569/start1272608,
boot4252105d. Config configs/evaluation/expanded_hpo_v1.json; protocol
 docs/ExpandedReg_Hyperparameter_Study.md. Explicit NEW study cap14400s(4h) announced
to user; previous R2 ledger/remaining196.1348s preserved separately, NOT reset.
3seed11one-factor trials from SAME original compact prior: backboneLRmultiplier.3
vs.1;weightdecay.001vs.01;EMA.99vs.999. Same1762671architecture,rawMAE,batch128,
16epochs/patience5,all627661train/58811val,seed11. No other architecture/data changes.
Historical control0.409193596verified and reused; CPUdefault engine weights bit-exact
against frozen original. HPO learner versioned; old sources unchanged.
Select complete-trial full validation only, threshold>=0.5%gain over control.
If PASS confirm winner seed23 (no paired baseline23), require same validationgain;
only FIXED seed11winner then goes to one known-public-test comparison. No test
sweep and no choosing betterseed ontest. If noqualifiedtrial, skipconfirmation/test.
13tests passed, Ruff/diff passed. Auto-resume requires exact HP/source fingerprint,
includingEMA. Completed exports reusable only with matching hashes/HP/data. Each
trial/confirmation bounded3500s and runtime admission;whole study4h. Source snapshot
immutable. Do not duplicate study/alterconfig after launch. Statusauthoritative
execution/status.json; generic StagePlan resume preserves elapsed budgets.
Old outcomes: cycle endpointval0.4195676→calmfinish0.4172788,stillNO_GO vsExpanded;
no newtest there. New HPO results not available yet.



23Nov user needs a better solution. Concrete cycle-end result completed:
reg_cycle_finish_v1 source4epoch6932val0.44199392→step8192val0.41956763 (5.074%gain),
trainprobe0.30551, exact baseline recomputation0diff. Still worse than bestExpanded
0.40919360; NO_GO/test unopened. Epoch-only sampling missed this low-LR checkpoint
before the old epoch5restart; no new architecture was used. Stage spent~132s.
A fixed2epoch cooldown LAUNCHED GPU0 artifacts/reg_calm_finish_v1,
PID353750/start979813/boot4252105d. See docs/Reg_Calm_Finish.md.
Same4.107Mauthor model, same loss/exposure/BNbatch1076/FP32, source Adam moments
preserved; only future LR is one cosine from3e-4to0, no repeated restarts.
Explicit new phase shuffle23 because source stopped mid-epoch; NOT generic64epoch
resume. Checkpoints explicitly generic-resume-disabled. True train627661 unique,
1864212presentations/epoch,2more epochs; no teacher labels or architecture changes.
Inherited517.4060s before overhead, stage caps420fit/80conditional comparison,
no original budget reset. Source beforestageval0.41957; test only if>=0.5%better
than currentExpanded0.40919, not merely source. Three cooldown tests and seven
cycle/reproduction tests passed; Ruff/diff passed. New source snapshot immutable.
Original best models retained; no quality victory over Malinois claimed yet.



23Nov user wants an actually better solution. Six-epoch author diagnostic COMPLETED:
best0.44199392at epoch4/step6932,final0.45157852at10398; CommonContrast stillbad0.4902.
A concrete measurement gap:1733updates/epoch versus restartT4096 means epoch-only
validation missed exact cycle minima. New bounded probe LAUNCHED GPU0:
artifacts/reg_cycle_finish_v1 PID342344/start937105/boot4252105d.
See docs/Reg_Cycle_End_Diagnostic.md. Fork validation-selected epoch4 checkpoint,
restore optimizer/RNG/loader, make1260original updates to8192and STOP BEFORE restart.
No architecture/LR/optimizer changes. Baseline must reproduce saved validation
within2e-5. Fullval before/after plus fixed1024trainprobe. Only if>=0.5%better than
currentbestExpanded0.40919360(not just source0.44199) export candidate and test;
else testunopenedNO_GO. New diagnostic checkpoint stops inside epoch and explicitly
is NOT generic-fit-resumable; original complete checkpoints preserved.
Remaining original allowance649.7515s before overhead; probe400/eval120s, no reset.
Seven relevant tests passed plus three updated cycle checks, Ruff/diff passed.
New source snapshot immutable. No universal winning-model claim before evidence.



23Nov continuation user-authorized after reproduction profile8epoch NO_GO.
Original reg_recipe_reproduction_v1 retained: epoch1val0.52418138/trainprobe0.44445,
fit163.42294s;7epochprojection1402.75s exceeded1100s continuation cap. No training
bug implied, do not rewrite failed admission. New stage LAUNCHED GPU0:
artifacts/reg_recipe_reproduction_rung6_v1, PID261796/start655934/boot4252105d.
See docs/Reg_Author_Recipe_Rung6.md. Smaller stop target6epochs (five more),
projection1010.54s<=same1100cap. Actual inherited remaining1464.73247s before
new overhead, no reset. Declared64epoch schedule/Adam warmrestartT4096 untouched.
Both checkpoints byte-identity cloned into separate run; optimizer/RNG/BN/shuffle
state resumes exactly. Parent checkpoints/receipts untouched. Five relevant tests
passed incl clone-vs-uninterrupted full model equality and parent hash preservation.
New source snapshot immutable; do not duplicate or alter original frozen trainer.
No test read, no candidate publication, only all-train/fullval diagnostic to6epochs.



23Nov user authorized reproduction investigation. CommonContrast COMPLETED32epochs,
validation0.49020255, NO_GO/test unopened. New author-style RECIPE DIAGNOSTIC
LAUNCHED GPU0 artifacts/reg_recipe_reproduction_v1: PID193518/start434541,
boot4252105d-f0ba-452e-b150-fc445a5db455. See docs/Reg_Author_Recipe_Reproduction.md.
Confirmed SE filtering on public train matches author policy627661rows,0differences;
train-only6SD would trim9rows (not historical global/private6SD reconstruction).
Critical exposure mismatch: author duplicates active>=.5 and enumerates BOTH fullRC
views. On current data304445active,1864212presentations/epoch (2.9701x prior epochs).
New run uses original AuthorTransferReg4107183, intact public Basset shared prior,
fresh original branches, AdamAMSGrad/author betas/lr.00326587/wd.000343821,
truebatch1076, per-step warm restartsT4096, explicitRCviews, FP32/clip1.
Precision/clip/seed/private rows/pretrain provenance not fully known; selection
uses RCmeanMAE while canonical author mixedloss is separately logged. No exact
historical replication or architecture-causality claim. Counter checkpointed in
optimizer groups; optimizer overrides generic fit driver and logs effective LR.
Declared64epoch resumable plan deliberately stops at8diagnostic epochs; PROFILE1
then measured gate and exactresume8, NOT full64training completion. No test read
under any condition. Whole627661train and58811val, fixed1024trainprobe metrics.
Remaining inherited allowance1637.4806s before overhead; profile240/continuation1100
/report30 within original budget. No reset. Seven targeted tests passed, Ruff/diff
passed. Freeze new source_snapshot; no duplicate or unapproved continuation64.



23Nov user rejects repeated unsuccessful architecture changes. Method audit:
artifacts/reg_method_audit_v1/cpu.json. On32actual train targets our normalized
L1+5KL equals original author criterion exactly; gradient maxdiff1.4e-9. Cache
hashes valid; no objective implementation bug found. Confirmed recipe mismatch:
author AdamLR.00326587,truebatch1076,active duplication>=.5 versus current
AdamW/sharedLR.0001/headLR.001,truebatch256,no duplication, custom head.
These are differences, NOT identified causes. Avoid inventing explanations or
calling another module combination a reliable path to victory. Next priority is
reproduce the uncompressed author's training recipe on the corrected public
train/validation within a separately bounded plan, then change one component
only after assessing that result. Exact private MPRA_ALL_v3 parity remains unknown.
Do not launch another speculative architecture sweep on frustration alone.
Current CommonContrast stage was still running at epoch27/32, bestval.49075434;
no new GPU job was launched for this CPU audit, no test read. Let the existing
bounded stage preserve its outcome; do not modify frozen sources or reset budget.



23Nov user requests research-led winning model; diagnosis and new candidate launched.
See docs/Reg_Recovery_Research.md. Spatial-LR completed NO_GO16epochs validation
0.4855597; test never opened. Fixed2048train/val GPU audit completed at
artifacts/reg_failure_audit_v1: Spatial0.37069/0.46996 vs Expanded0.25361/0.39402;
train-only BN recalibration no recovery0.37155/0.47020. Subset metrics are NOT
full validation; do not call this proof that all Basset/CNNs fail.
New CommonContrastReg3901280params LAUNCHED GPU0 artifacts/reg_common_contrast_v1:
PID128268/start260427/boot4252105d-f0ba-452e-b150-fc445a5db455.
Intact3567900Basset shared weights, custom common+zero-sum-cell-contrast decoder;
no SVD/compression, no published-Malinois MPRA teacher predictions. CPU actualtrain
shared-feature maxdiff0 confirmed. Full627661train/58811val,32epochs/patience5,
truebatch256,normalizedL1+5KL,AdamW,sharedLR1e-4/headLR1e-3,first-epoch warmup,
cosine32,full600RC; no EMA/active-upsample. Profile1 SAME32schedule→runtime/memory
admission→resume cap2400s; finaltest only if >=0.5%fullval improvement over0.40919360.
Original inherited allowance2977.342116s before queue overhead; no reset or GPU1.
11combined tests plus new runtime gate passed (12targeted cases total), Ruff/diff
passed. Source snapshot immutable. Do not edit frozen new inputs or duplicate job.
Research sources MPRALegNet/ConvNova support task-specific CNN exploration, NOT a
claim this candidate beats Malinois. No new model quality result yet.



23Nov2026 user resumed BassetSpatial-LR128 after interrupted preparation.
IMPLEMENTED/TESTED/LAUNCHED GPU0 artifacts/reg_spatial_lr_v1. Process record:
PID31977/start66679/boot4252105d-f0ba-452e-b150-fc445a5db455 (old boot IDs are stale).
See docs/Reg_Spatial_LR_Experiment.md. Direct Basset conv1..3/shared normalization,
rank128SVD2600→128→1000, fresh MPRA branches,1967983deployment params.
Full627661train/58811validation, trueBNbatch256,16epoch schedule/patience5,
normalizedL1+5KL,AdamW3e-4/wd.000343821,stochastic full600RC train and2passRC eval.
No EMA, no active upsampling, no published-Malinois MPRA teacher labels.
Profile1 same16schedule→time/memory admission→resume; maxfit3000s, compare240s.
Remaining inherited allowance3627.906315s before queue overhead, no reset.
Referencevalidation ExpandedReg0.409193596; newcandidate requires>=0.5%gain before
reopening same known public test. No new independent-test claim.
Real train-only CPU audit32DNA: rawlinear relativeRMSE19.17%,afterBN/ReLU51.34%,
weightenergy retained72.4249%. PASS means finite outputs/gradients, not preserved
predictive quality; substantial initialization distortion is explicitly recorded.
12tests passed (spatial/full-author/expanded), Ruff/diff checks passed.
Do not edit frozen spatial source_snapshot or duplicate this job. Data/weights
remain ignored LOCAL_USE. Previous expanded and all ancestor runs completed.



Latest architecture-research decision after expanded result: see
 docs/Reg_Next_Architecture_Decision.md. ExpandedReg COMPLETED: validation0.40919360,
public test0.37061601 vs compact0.37389547 and Malinois0.34544031;1.762671M,
not a quality victory. Larger warm-started residual expansion gave only0.877%test
gain; do not blindly add more blocks. Preferred next hypothesis BassetSpatial-LR128:
direct verified Basset convolutions/BN/full600construct/13-position map, factorize
2600→1000linear into2600→128→1000, fresh task branches. Exact proposed1967983params.
CPU spectra on actual parent: rank128retains72.4249%weight squared norm (NOT predictive
accuracy); channel32alternative only62.2114%, rejected as first choice. Artifacts
reg_next_architecture_audit_v1/*.json. Candidate is an adapted Basset/Malinois-family
model, not a claim of entirely novel architecture; no MPRA teacher predictions.
Next work includes prototype, transfer/reconstruction tests, train-only feature
check and bounded GPU profile. NO new GPU training launched in this research turn.
Remaining inherited original budget3627.906315s; never reset or imply full60epochs
fit automatically. Compare next validation to0.40919360, not older compact value.



Latest user request: implement and launch1–2M more expressive activity encoder.
LAUNCHED GPU0 artifacts/reg_expanded_v1, coordinator PID576777/start1667087,
boot e6c595d9. Remaining inherited allowance6624.572391s, no reset.
See docs/Reg_Expanded_Encoder.md. ExpandedReg1762671params (847296new): four
zero-output residual multiscale depthwise7/15+gated-pointwise blocks inserted
into the trained compact encoder. Exact FP32 eval parity against actual refined
parent on real train sequences confirmed; no teacher predictions or new data.
Inherited weights lr3e-5, new blocks3e-4, AdamW/.01, rawMAE, EMA.999,
16epochs/patience5/full627661train and58811validation. Profile1 same16schedule
→ measured runtime/memory admission → resumable continuation capped5400s.
Candidate export/test requires >=0.5%validation MAE improvement over compact
parent0.4151361. Otherwise explicitNO_GO/test unopened. Frozen source snapshot;
do not duplicate, restart with reset budget, or edit its new source inputs.
11 targeted tests passed (expansion/EMA/full-author), Ruff/diff checks passed.
New weights/data remain ignored LOCAL_USE; no superiority claim before results.

Previous MAE refinement COMPLETED: public test0.37389547 vs previous0.37415384
(only0.069% improvement), Malinois0.34544031; Brier0.07860053 vs0.07910415.
Validation gain0.521% did not transfer strongly. Thus this stage changes encoder
capacity rather than repeating identical refinement. Older pending states below
are historical; lentiMPRA, SatMut and compact MAE refinement all completed.



Latest user request20Nov: win against Malinois on the same full activity benchmark.
New targeted stage LAUNCHED GPU0: artifacts/reg_mae_refine_v1, process record
coordinator_process.json PID432160/start1282114/boote6c595d9. Parent lenti and
satmut_edits both completed; remaining inherited allowance7480.6859s, no reset.
See docs/Reg_MAE_Refinement.md. Same915375parameter Gated architecture, warm-start
completed full-author best epoch18, pure raw MAE fine-tune lr3e-5/AdamWwd.01,
EMA.999 selection,6epochs max/patience3, full627661train/58811val. Scale-head weights
frozen, fresh optimizer. Profile1→runtime admission→resume same6schedule.
Only >=0.5%fullvalidation MAE gain exports candidate and opens known public test;
otherwise NO_GO/test remains unopened. Frozen published test predictions reused
only after exact identity/label/mask verification. Ten relevant tests passed,
Ruff/diff checks passed. Do not edit new frozen source snapshot or duplicate job.
Current quality target requires7.674%testMAE reduction; no improvement claimed yet.
Parent measured-edit/lenti results now exist, do not describe them as still queued.



Latest20Nov measured-edit implementation: see docs/Reg_Measured_Edit_Model.md.
SatMut Kircher2019 pinned/downloaded;21 genomic contexts9843bases,0REF mismatches;
28932unique measured coefficient labels (22270train/2360val/4302test),15/3/3whole families.
Replay310153train lenti rows,16held-locus rows purged. Direct-map909792params vs
matched paired904544, same feature-only prior/data/loss/sampler, profile5→bounded80epochs,
patience15. Tests18passed across new/edit and existing lenti/full-author modules; real CPU
forward/backward audit PASS in artifacts/satmut_source_audit_v1/prepared_audit.json.
Queue scripts/follow_reg_edits.py → artifacts/satmut_edits_v1 after lenti, inherited
remaining budget only, GPU0. Never duplicate or edit its frozen input sources once
source_snapshot exists. Outputs are approximate learned effects, not exact ISM/new
wet-lab truth; empirical residual scale,3test families/one seed do not establish SOTA.

Full-public-author comparison COMPLETED:627661train/58811val/62582common test;
Gated915375params MAE0.3741538440/Brier0.0791041547 versus published Malinois4107183
MAE0.3454403068/Brier0.0738910530. Selected epoch18, stopped after30epochs. We are
smaller4.486x but do NOT win quality. Receipts artifacts/reg_full_author_v1.
Lenti queue now running, no restart; preserve source hashes. Older text below saying
full-author still active or SatMut not integrated is historical and superseded here.


Strategic request20Nov: substantive superiority beyond a single metric. See docs/Reg_Decision_Product_Strategy.md. Proposed target is compact measured edit-effect/ranking and experimental-panel selection with transfer/reliability, not a claim that generation/UQ are novel or current models already win. Preserve current full-Gosai and queued lentiMPRA runs. Next dependency after those: integrate real saturation-mutagenesis pairs and decision-pool benchmark before changing architecture. A fast per-position edit-effect head is a hypothesis requiring measured labels and comparison with batched/accelerated ISM; no new GPU experiment/budget is allocated by this strategy note.

Second-source queue LAUNCHED GPU0: `artifacts/lentimpra_context_v1/status.json` waiting_for_full_author_comparison. Eight tests passed plus real-train CPU forward/backward audit PASS; registry/Ruff/diff checks passed.128explicitly unmeasured mutation candidates generated at artifacts/lentimpra_candidates_v1/unmeasured.jsonl. Source-data audit prepared_audit.json confirms WTC11 supplied averages match grouping by first underscore (mixes shuffled controls); corrected physical-pair targets are used only in the documented new benchmark view. Current reg_full_author_v1 training continues unchanged. Do not duplicate queue or edit its frozen lentiMPRA source/config/docs while waiting/running. Final results are not yet available for either current full author fit or the queued new model.

Latest20Nov expansion authorized: real second source lentiMPRA added. Nine pinned author/ENCODE files391404916bytes verified in ignored data/raw/lentimpra_agarwal2025; source rights recorded (authorCC-BY4/ENCODE released data). Prepared data/processed/lentimpra_v1:365775physical measured rows,310169train/29332validation/26214test/60quarantined;365775artificialRC copies removed as independent measurements. WTC11 supplied averaging has180mismatching rows; original targets preserved and true physical-pair means reconstructed. ContextRegressor893918 implemented with train-only per-context scaling and measured source-specific heads. Candidate generator produces only explicitly unmeasured mutations; inference reports model estimates. Queue scripts/follow_lentimpra_context.py only after active full-Gosai comparison completes, inheriting remaining budget; profile1→quality/runtime admission→same24epoch schedule/patience6, fit cap3600s. Do not change frozen current full-author code. See docs/LentiMPRA_Expansion.md and configs/data/regulatory_sources.json. SuRE/saturation sources listed as next integrations, not already downloaded/trained.

Full-author stage LAUNCHED GPU0: `artifacts/reg_full_author_v1`. Cache preparation completed (627661train/58811validation), exact/RC chromosome leakage audit PASS. Current job profile, same60epoch schedule interrupted at2 then resumed after measured budget admission. Test remains unopened by fitting/cache builder; final comparison uses all eligible7/13 for both models. Three full-author tests and Ruff passed. Current state: execution/status.json. Do not restart cancelled inner followers or mix old subset metrics with this new split.

USER OVERRIDE20Nov: replace inner-subset continuation with full public author train/validation/test. New `artifacts/reg_full_author_v1`: all627661eligible public train rows (668946before common all-assaySE<1 filter), full58811validation19/21/X, final full eligible test7/13 scored identically for GatedReg and Malinois. No extra train holdout. GatedReg915375 with existing train-only feature encoder; fresh supervised60epoch schedule, MAE selection/patience12, two-epoch profile continues without restarting after budget gate. Old waiting finish follower CANCELLED; old subset coordinator stopped after saved epoch20, elapsed1241.439271s. Inherit12611.629268s, no budget reset. See docs/Reg_Full_Author_Split.md. Do not restart older inner followers or claim exact historical MPRA_ALL_v3 parity.

Evaluation clarification audited20Nov: see docs/Reg_Benchmark_What_We_Measure.md and artifacts/benchmark_integrity_audit_v1/report.json. Common Malinois scores0.367347MAE/0.076615Brier are OUR recomputed scores on4096author-validation19/21/X objects, not paper-test scores. Distinguish from67589inner-development used by our trainer. Independent NumPy recomputation matches,128freshGPU predictions exactly match archive; processed labels/encodings verified. Custom masks/subsampling differ from notebook filtering. No full paper replication or fresh independent-test claim; frozen benchmark/training unchanged.

Latest20Nov quality push: active24epoch feature run remains unchanged. Conditional follower `scripts/follow_reg_feature_finish.py` → `artifacts/reg_gated_features_finish_v1` waits for verified rung24, then promotes only if innerBrier≥0.5%better than random-init24 and MAE≤0.4063903514, plus inherited-runtime gate. If PASS, restore state and finish original60epoch schedule/patience12, then paired inner report and common Malinois comparison. If NO_GO, record and stop; no arbitrary new model. Fit cap7200s, reports180+300s; overlapping wait charged once through parent. Four promotion tests passed, Ruff passed. See docs/Reg_Gated_Feature_Finish.md. Do not duplicate follower, alter frozen sources or claim victory before results.

Latest20Nov: feature transfer rung8 COMPLETED, receipts to verify before promotion. Inner uncalibrated Brier0.0873720720 vs random-init same8epoch rung0.0889514759 (1.7756%lower); innerMAE0.4063903514, calibratedBrier0.0870402232. User requests further work: continue preserved checkpoint to24epochs in `artifacts/reg_gated_features_rung24_v1` onGPU0, same60epoch schedule/optimizer/RNG, no extra pretrain. Inherit13853.068539s after parent1043.275316s; fit cap2400s, report180s. Same24epoch historical reference bestBrier0.0845236257. No automatic60epoch promotion. See docs/Reg_Gated_Features_Rung24.md.

GPU pilot PASS for `reg_gated_features_v1`:32updates, train-probe featureMSE1.445786→0.849668; fit0.9054s. Runtime admission PASS: projected feature fit321.58s and fine-tune1123.21s (margins included). Coordinator launched GPU0; currently feature_pretrain, then fixed8epoch fine-tune and inner report queued. Three feature-transfer tests and Ruff passed. This is a fit/runtime result, not biological quality. Read execution/status.json for current phase; do not duplicate the queue or modify its frozen code/docs.

Current user-authorized compact experiment: `artifacts/reg_gated_features_v1`, GPU0,915375deployment parameters. Raw Basset shared features only (task heads deleted), train-only2epoch encoder transfer, temporary projection discarded, then unchanged GatedReg loss/schedule for8epochs. Pilot32steps→runtime admission→feature transfer→rung8→inner report. Pilot encoder discarded; no new external data or Malinois task predictions. Inherited14896.343855s, no automatic60epoch promotion. See docs/Reg_Gated_Feature_Transfer.md; preserve all frozen old code.

Completed rung24: `artifacts/reg_basset_rung24_v1`, all receipts verified. Best innerMAE0.4330515535 at epoch22; last0.4349973015 at24. Improvement from rung8 is2.511%, but MAE remains10.993% above completed GatedReg0.3901613687 (different objective/duration; not equal-budget architecture attribution). GPU job ended normally at declared boundary; no continuation queued. Remaining inherited budget14896.343855s. See comparison.json and docs/Reg_Basset_Transfer.md. Reassess sampling/optimization before allocating full60.

Latest: user authorized continuation to24epochs. GPU0 stage `artifacts/reg_basset_rung24_v1` resumes a preserved copy of rung8 checkpoint at33400updates, same optimizer/RNG/loaders and fixed60epoch cosine schedule, activity duplication OFF. Parent rung8 completed: innerMAE .44420571 vs fresh .51779882 (14.21%lower, single seed). Remaining inherited allowance15576.6586s after charging parent312.9422s; job cap1800s. Original rung8 files remain unchanged. No automatic24→60 promotion; inspect completed rung24 before deciding. See docs/Reg_Basset_Transfer.md.

Active Basset initialization isolation: artifacts/reg_basset_rung_v1, GPU0,4107183params/3567900transferred, stopafter8 of fixed60 schedule, max1800s, remaining15889.6008s. Public parent safely loaded; exact pretraining splits unverified. Same recipe as fresh baseline, activity duplication OFF to isolate warmstart. Masked activity sampler implemented/tested for subsequent experiment. See docs/Reg_Basset_Transfer.md.

Important Methods correction: Malinois reports pretrained PyTorch Basset initialization (family now identified), plus full600bp RC and duplication of active oligos>0.5. Exact parent checkpoint provenance/mapping still unverified. Prioritize parent artifact audit and sampler/filter parity over another arbitrary architecture. See latest section docs/Reg_Recipe_Audit.md.

Current: Pos8 finished, ~3%worse -> close branch. Both32step recipe diagnostics completed finite, no quality ranking. ActiveGPU0 `artifacts/reg_author_rung_v1`: fresh-random author4107183 architecture, full600bp, maskedL1KL, AdamW3e-4, predeclared60epoch schedule interrupted at8, max1800s. Remaining16207.7864s inherited. Exact resume test passed. No automatic fullrun/promotion; inspect innerMAE before continuation. See docs/Reg_Recipe_Audit.md.

Recipe audit executed; see docs/Reg_Recipe_Audit.md and artifacts/reg_recipe_audit_v1/audit.json. Fresh-random Malinois4107183 GPU smoke passed. After active Pos8, bounded two-recipe32step TRAIN-ONLY pilot queued via scripts/follow_reg_recipe_pilot.py -> artifacts/reg_recipe_pilot_v1, cap650s deducted from inherited allowance. This is optimization diagnosis, not validation quality or exact author reproduction. No full NAS/multi-seed launch yet.

**Latest strategic override (19 Nov):** user permits size up to Malinois4107183parameters, smaller preferred, and requests disciplined research over ad hoc runs. Follow [Malinois win strategy](docs/Malinois_Win_Strategy.md). Existing Pos8 unchanged; no new long-run queues from the previous hypothesis chain. First audit training/input parity, then costed small multi-fidelity recipe/architecture search within remaining budget. No100% superiority promises; teacher exposure to inner-dev must be accounted for.

Latest: GatedReg loss completed; direct Malinois comparison still loses (MAE.41607vs.36735). New Pos8Reg998319 experiment `artifacts/reg_pos8_gpu0_v1`: eight bins, same loss; see docs/Reg_Pos8_Experiment.md. Profile/admission then fresh training and paired inner-dev report within inherited budget. No outer/test checkpoint selection.

GatedReg loss ablation ready/queued after active attentionGPU0v2: `artifacts/reg_gated_loss_gpu0_v1`, `scripts/follow_reg_gated_loss.py`. Same915375 architecture, L1+5assayKL+Brier, unchanged Brier selection; see docs/Reg_Gated_Loss_Ablation.md. Preserve original budget and source snapshots; do not duplicate queue.

Current override: CellReg profile completed but runtime admission NO_GO (14668.8s forecast >10800s cap); no main CellReg fit. Attention v1 follower consequently exited NOT_RUN. Independent AttentionReg now launched on GPU0 as `artifacts/reg_attention_gpu0_v2`, remaining29473.8885s after all prior costs/report reserve. Do not restart v1 queues. Three-model suite report cannot complete without CellReg; compare completed models only in next reporting step.

Architecture screen: [CNN/cell/attention](docs/Reg_Attention_Screen.md). AttentionReg823191 implemented, tests/GPU smoke passed; follower `scripts/follow_reg_attention.py` queues after CellReg, inherits original remaining allowance, automatically reports paired three-model development comparison. Do not duplicate queues or alter frozen sources. Loss ablation/multi-seed confirmation not started.

CellReg943983params implemented/tested; successor queue `artifacts/reg_cell_gpu0_v1` via `scripts/follow_reg_cell.py`. Wait for active GatedReg (not controls), then strict remaining-budget profile/admission and training. Do not stop GatedReg or duplicate queue. Loss unchanged; no claim of superiority.

Последнее решение: [GatedReg research](docs/Reg_Gated_Research.md). Custom CNN915375params, full-resolution6blocks + identity-initialized channel gates, canonical orientation. Приоритет: `artifacts/reg_gated_gpu0_v1`; GrammarReg остановить/сохранить как отрицательный промежуточный результат. Расходы всех предыдущих запусков переносить без сброса. Ниже сохранена история.

**Актуальный приоритет пользователя: пробовать архитектуру сразу.** Контрольный R2 остановлен с сохранением checkpoints; ожидающий MillionReg отменён до training. Активный запуск GrammarReg798290 на GPU0: `artifacts/reg_grammar_gpu0_v1/execution_plan.json`. Сначала двухэпоховый профиль на реальных данных, затем автоматически fresh60epoch/patience12 при admission. Остаток исходного бюджета36691.1116s; не запускать старые очереди. Receipt: `artifacts/compact_reg_r2_supervised_gpu0_v3/grammar_priority_migration.json`. Ниже исторические планы, текущий приоритет имеет преимущество.

Новый custom candidate **GrammarReg: 798290 parameters** реализован: [architecture and execution gates](docs/Reg_Grammar_Architecture.md). CNN + BiGRU + assay positional head; отдельный trainer и тесты. Не поставлен в full-training очередь: сначала завершить текущие R2/MillionReg, затем profile только в остатке исходного бюджета (учесть GPU smoke). Победа не подтверждена.

**Цель теперь строгая≤1000000parameters.** Research/решения:
[Million Reg research plan](docs/Million_Reg_Research_Plan.md), первоисточники
проверены18ноября2026 (PARM,DREAM,ConvNova,AlphaGenome2,NTv3,DART-Eval).
Очередь architectureGPU0v4 остановлена до train; вместо неё strict960954param
candidate в `artifacts/compact_reg_r2_million_gpu0_v1/status.json` через
`scripts/follow_reg_million.py`. Parent60epoch controls продолжаются без изменений.
Budget — только parent remainder, не новый12h. PARM код/weights не интегрировать:
custom evaluation license, просмотренные implementation downloads удалены.
Loss helper L1+assayKL реализован/протестирован, но не включён в active training.

Последнее восстановление: active R2 `artifacts/compact_reg_r2_supervised_gpu0_v3`,
архитектурный follower `artifacts/compact_reg_r2_architecture_gpu0_v4/status.json`.
Предыдущий GPU0v2 завершил оба профиля, но admission отклонил прогноз каждого
60epoch run>10800s из-за concurrent2M. Gates сохранены; теперь2M завершён, profiles
повторяются на свободнойGPU0. Cap39491.7331s =43200−2773.1215wait−935.1454profiles.
Не возобновлять старые очереди и не сбрасывать затраты. 2M3seed report завершён:
mean development Brier0.084924vs699k0.086483,gain1.803%,все3deltas отрицательны;
`artifacts/reg_scaling_followup_v1/comparison.json`. Это development-selected result.

**Перенос по указанию пользователя:** активный R2 stage теперь
`artifacts/compact_reg_r2_supervised_gpu0_v2` наGPU0 без wait job, параллельно хвосту
2Mseed47. Coordinator и первый профиль запущены. Архитектурный follower:
`artifacts/compact_reg_r2_architecture_gpu0_v3/status.json`. Старые ожидающие
coordinator/follower остановлены с проверкой process identity; training там не было.
Receipt `artifacts/compact_reg_r2_supervised_v1/gpu0_migration.json`.
Из43200s вычтены2773.1215s старого ожидания; новый cap40426.8785s, architecture
получит только его остаток. Не возобновлять старые GPU1 очереди и не дублировать v2.

Актуальный R2 запуск: [supervised1M](docs/Reg_Supervised_R2.md),
`artifacts/compact_reg_r2_supervised_v1`. Coordinator запущен с ожиданием свободной
GPU1 после specialist stage, затем profiles/admission и fresh canonical/RC
1M60epochs/patience12. Teacher не используется; cap12h включая wait, учитывать
в будущих R2 продолжениях без сброса. Не дублировать process/queue.
Source audit PASS:668946objects/1943790observed labels совпали с исправленной
TableS2, validity masks совпали. Exact historical MPRA_ALL_v3/parent data неизвестны.
Архитектурная ветка [assay positional R2](docs/Reg_Architecture_R2.md) реализована:
1057570params,тот же encoder160/6,8bins и assay-specific attention. Follower
`artifacts/compact_reg_r2_architecture_v1/status.json` ждёт supervisedR2. Его cap
только остаток43200−parent elapsed; не новый12h budget. Profile/admission обязательны.
Gain пока не измерен. Следующие normalization/loss hypotheses проверять по одной.

План следующего quality этапа: [Compact Reg R2](docs/Compact_Reg_Quality_Plan.md).
Цель≤1.2Mparams с parity/superiority к Malinois, location distillation + assay-specific
positional readout,2×2 ablation и новый независимый evaluation. Proposed R2 cap12GPUh;
план ещё не запущен, сначала завершить активные comparisons и freeze/admission.
Не обещать accuracy parity заранее; текущие data/weights права LOCAL_USE сохраняются.
Уточнение: сначала dataset/recipe parity audit; KD optional, не обязательный основной
путь. До аудита R2 план пересобрать. Exact author MPRA_ALL_v3 row alignment и parent
weights training data неизвестны; не утверждать доказанный больший pretraining corpus.

Specialist comparison: [протокол](docs/Specialist_Benchmark.md), active stage
`artifacts/specialist_benchmark_v1` наGPU1, cap3h, Malinois inference завершён,
HumanLegNet profile/admission/full20epoch+evaluation идут последовательно.
Malinois готовые веса нельзя сравнивать на inner-dev (он был в его train):
использованы validation19/21/X,512cal/4096eval200bp, group-disjoint. Это author
validation, не новый independent test. Первый result: MalinoisMAE0.36735/Brier0.07662
vs Minimol1M0.42612/0.08753 — Malinois сильнее. Не заявлять parity/SOTA на основании
выигрыша против Carbon. HumanLegNet — реальный pinned author model с3output
адаптацией/MSE/RC; не исходный surrogate recipe, не exact author training recipe.

Запрошен внешний benchmark Carbon-A-1.2B/Carbon-X. Запущен отдельный bounded
offline pilot наGPU1: `artifacts/carbon_benchmark_v1`, cap2h total/1h each.
Recovery: Carbon-A result в `artifacts/carbon_benchmark_v2/carbon_a/result.json`;
Carbon-X active stage `artifacts/carbon_benchmark_v3` (versioned dependency fix,
исходная selection неизменна, прошлые затраты вычтены из cap).
Оба Carbon benchmark jobs завершены: сводка `artifacts/carbon_benchmark_v3/summary.json`.
Primary128object Brier:699k0.094428,CarbonA frozen ridge0.220952,
CarbonX NF4 zero-shot calibrated0.189169,train-prior0.177358. Сравнение не data-matched;
не объявлять общую superiority над Carbon/LLMs. Нужен matched adaptation track.
См. [протокол Carbon](docs/Carbon_Benchmark.md). Не дублировать; сначала journals
и `carbon_a/result.json`, `carbon_x/result.json`. Carbon-A frozen features+ridge,
Carbon-X NF4 zero-shot Yes/No; общий128object development,64cal. Practical pilot,
не matched-data и не independent test. R1 training budget не сбрасывается.

Ближайший приоритет: компактный Reg на реальных MPRA данных, корректные сравнения
и пригодный для использования research inference. Не выдавать synthetic Decision
за биологическую точность и не объявлять superiority ко всем внешним моделям.

Актуальный отчёт: [пакет, CPU и capacity controls](docs/Reg_Evidence_and_Controls.md).

- Reg3×3 завершён. Positional family прошёл official chromosome test: Brier0.08607769
  vs Huber0.09030734, gain4.68%, paired CI delta[-0.004702,-0.003728], все3seed deltas
  отрицательны. Результат `artifacts/reg_independent_followup_v1/evaluation/result.json`.
  Test уже открыт: не использовать для тюнинга/нового независимого подтверждения.
- Готов immutable `artifacts/reg_positional_research_v1`:3predeclared seeds,
  safetensors/calibration, evidence, автономный runtime; portable smoke PASS.
  Default seed11, не лучший по test.4.68% — mean across seeds, не default/ensemble.
  Raw data/test predictions/optimizer checkpoints в package не включены.
- CPU derivative `artifacts/reg_cpu_deployment_v1/seed11_cpu` завершён. Веса те же,
  temperature fit только inner-calibration; CPU dev Brier0.08669024. Это не новая
  независимая CPU оценка; старый strict CPU-vs-GPU parity NO_GO сохранён.
- **Завершён** `artifacts/reg_capacity_controls_v1`:2profiles, затем при
  admission PASS6fresh jobs: seeds11/23/47 × huber_matched(695234params) /
  positional_huber(682114params). Это post-holdout development diagnostic;
  старый test не переиспользовать. Profile/budget gates в frozen plan, cap4GPUh.
  Conservative R1 accounting:6historical+8first-series+4controls=18из24GPUh.

История восстановления 2026-11-18: на момент resume завершены4из6full controls.
Seed47 huber_matched прервался после4epochs; после перезагрузки хоста coordinator
возобновлён с checkpoint, без сброса elapsed/job/stage budget. Запись запуска:
`artifacts/reg_capacity_controls_v1/coordinator_resume_20261118_process.json`.
Оставшиеся seed47 jobs и report затем завершились по прежнему frozen plan.

Читать journals/admission/diagnostic, проверять живые PID/start token/boot ID через
`scripts/inspect_training.py` на host. Не дублировать jobs, не менять frozen source
inputs, не продлевать бюджеты молча. Старые receipts и evaluation source snapshots
сохранять. Exact numerical re-verification исходного protocol требует
OMP_NUM_THREADS=2, как в frozen follower; default threading может дать ложный
exact-float mismatch. Новые engines versioned, старые файлы не править ради controls.

После controls: понять вклад capacity/readout/objective; затем clean5M comparator
и обоснованный1M/2M screen на train/dev. Новое независимое подтверждение требует
нового holdout/внешнего study с разрешёнными правами. Ранжирование доступно в SDK,
но экспериментальный hit enrichment пока не подтверждён.

Запущен [scaling этап](docs/Reg_Scaling_Next.md): отдельные `reg_scaled.py`,
`reg_scaling_engine.py`, `train_reg_scaling.py`; измеренные размеры699139/1088963/
1978131parameters. Controls завершены: development gain3.995%vs matched Huber,
3.814%vs positional_huber, все3seeds. Frozen plan `artifacts/reg_scaling_v1`:
profiles1M/2M → admission → два seed11 runs → paired screen.json; cap6h.
Общий conservative reservation18+6=24GPUh. Дополнительные seeds не запускать
с новым6h budget: они должны учитывать уже потраченное время этого этапа.
Условный follower уже запущен: `artifacts/reg_scaling_followup_v1/status.json`;
process record `artifacts/reg_scaling_v1/followup_process.json`. Он после полного
screen сам выбирает promising размер и запускает seeds23/47 только при admission.
Не запускать параллельный дубликат. Новый cap=21600−parent elapsed. Скрипты:
`follow_reg_scaling.py`, `report_reg_scaling_followup.py`.

279tests passed,1slow deselected. Весам/данным остаётся LOCAL_USE, release NOT_READY.
Публикация/push/коммит не выполнялись. Исторические планы:
[исходный real-data протокол](docs/Reg_Real_Data_Priority.md),
[SDK/CLI](docs/Reg_Tiny_Inference.md),
[Decision diagnostics](docs/Execution_2026_11_17_Next.md).
Decision composition stage — завершённый NO_GO; curriculum подготовлен, новый
LoRA train не запускался и сейчас не приоритет.
