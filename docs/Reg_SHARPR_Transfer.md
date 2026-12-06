# SHARPR integration and bounded transfer pilot (24Nov2026)

First newly integrated functional source beyond existing lentiMPRA/satMut.
Pinned public counts/design ZIP26,414,463bytes, SHA5dfd1d3750a3d4bdec2b505a25613ae377ceb45de2f3618de37be95bdabff903.
No model/code archives imported. Attribution LICENSES/SHARPR_Attribution.md;
source lock configs/data/sharpr_ernst2016.json. LOCAL_USE/no redistribution.

Prepared data: data/processed/sharpr_v1/data.parquet and manifest.json.
351983DNA constructs retained with at least one context DNA>=20; train301503,
validation24814,test25666. Train13196locuscomponents,298319canonical145bpconstructs,
1078150observed cell/promoter targets. Of canonicaltrain constructs5639 are exactly
contained in rawGosaitrain or contain a shorterGosaitrain; remaining292680 are new
by that exact-sequence criterion. Do not call them292680independentnewloci.
Sources contain183missing tilepositions; availabletiles overlap according toactual
5bp index offsets. Six raw constructs containN; all fail finalcoverageQC here.
Never fill missingDNA or convert RNAzero into exclusion. LowDNA-all-context135154
constructs excluded. Parent overlapping intervals andcanonicalRC group splits;
heldchr7/13test,19/21/Xval, neverpretraintrain. Gosaiheld rawsequence metadata read
withoutactivitycolumns;1274total heldmatches are inheldchromosomes already,
no additional TRAINcomponents needed quarantine. No broadhomology claim.

Four targets kept separate: K562/HepG2 ×minP/SV40P. Mean2replicate log2RNA/DNA,
pseudocount1, depth denominators TRAIN-QC-only per design/context. Auxiliary scales
mean/std fitted TRAIN-only. These are quantitative measured readouts, not inferred
base scores and not interchangeable withGosai log2FC.

Pilot IS warm-start sequentialtransfer from best1819506readout model, NOT broad
from-scratch pretraining. It establishes import and tests whether this task can
improve useful representations within limited time; a negative pilot cannot rule
out larger multi-source/pretraining schedules.

Three arms from SAME bestsource:
A none: encoder unchanged, same existing residualhead refit onGosai.
B gosai: fresh auxiliary144→128→3 head, normalizedGosaiHuber encoder adaptation.
C sharpr: fresh auxiliary144→128→4 head, normalizedSHARPRHuber encoder adaptation.
B/C SAME updates; C covers full SHARPRtrain twice if cost admits, otherwise once.
B may cover fewer than twoGosaiepochs; log actual presentations andwalltime.
EncoderLR3e-6, auxhead3e-4,AdamWwd.01,cosine,FP32,clip1,dropoutactive only inauxphase,
no RC augmentation. Auxiliaryheads discarded before export. No labels fromhelddata
used inpretraining. B distinguishes data/task transfer from generic extra updates,
but targettype/length/headoutput differ naturally; not a fully matched-task proof.

Afterphase, allencoder/primaryheadweights frozen/eval, refit EXISTING144→384→3
residualhead at3e-4/wd.01/16epochs/cosine/batch128/clip1,rawMAE; same seed11shuffle.
No extra deployparameters:1819506. Features temporaryGPU RAM, not trainfiles.
Source readout initialization reused, no chains of appended heads. Compare full
58811validation everyepoch; initialpostaux weights eligible. A starts at verified
best0.4005653134; original source preserved globally whatever B/C do.

Promotion: >=0.5%gain vs original source; no cell>1%worse; weak/moderate<=0.5%worse;
strong at least1%better. C additionally>=0.5%better than BOTH A andB. If B/A itself
qualifies, keep it as recipe result without claiming external data helped.
GroupCI vs fixed INITIAL bestsource must haveupper<0; descriptive on reusedval.
Same selected arm seed23confirmation (new auxiliaryhead/shuffle; sameinitial source),
require source/activity guard; C also beats fixedseed11controls. Only fixedseed11
winner gets knownpublictest using established state-compatible evaluator.
Not paired2seedencoderinitializations; no seed23test/no testreselection.

GPU0only, parent reg_activity_corrector_v1 actualremaining2184.88650s,
newallocation0. Whole study hardcap1800s includingprofile/conditionalconfirmation.
Timing-only admission reserves allthreearms +confirmation+comparison beforefits.
Repeated snapshots are not implicit exact replay resume; no reset/retry on failure.
Expected outcome is measured transfer evidence, not promised Malinois victory.
