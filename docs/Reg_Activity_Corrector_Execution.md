# Activity correction execution v1 (24Nov2026)

Implements docs/Reg_Activity_Aware_Next.md. Only Gosai train/validation used for
training/selection; best1819506source fully frozen. Mean/std and per-cell activity>=2
priors useTRAIN only.147features=144summary+3sourcepredictions, not labels.
Inference forward accepts x/pad_mask only. No new raw data or teacher predictions.

Plain147→128→3 adds19331params(total1838837); gated expert147→96→3 plusgate147→32→3
adds19334(total1838840). GateBCE weight.05, threshold2, pointlossrawMAE. Expert output
zero-initialized for unchanged initialmu. Gateprior train-only. Uniform sampleorder,
batch128/AdamW3e-4/wd.01/cosine/clip1/16epochs,seed11; cost-only profile may shorten
both equally BEFORE fitting. No EMA. Frozen features are ephemeralGPU RAM only.

Oneworker avoids recomputing large frozen feature matrices for A/B/confirmation.
Hardjobcap800s, inheritedactualremaining2380.04847s,newallocation0. Extraction deadline
180s, pairedfits240s, conditionalconfirmation180s; remaining margin covers small
profile/groupbootstrap and conditionalcomparison. No implicit resume or budgetreset.

Checkpoints selected by lowest full-validation meanMAE (step0 may remainbest), THEN
all prespecified activity/per-cell/CI gates applied. Do not select a different epoch
post hoc for stronger-looking subgroup numbers. Gated must improve bothsourceandplain
by0.5%, strong>=2improves2%, weak/moderate<=0.5%worse, cells<=1%worse.
Plain may qualify independently by same source/activity guards. GroupCI descriptive;
validation reused. Secondseed23 changes newheadinitialization and shuffle, same frozen
source. For gated confirmation also require margin vsfixedseed11plain; no plain23
branch, do not claim paired full-model two-seed evidence.

Only fixed seed11winner after confirmation gets one knownpublictest. Testseed23
never evaluated/selected. Test has previously been inspected inproject; not fresh
release evidence. Export is reloaded and checked on actualDNA vs cached features.
Existing scale output unchanged because SOURCE stays fully frozen; no new probability
calibration or activityBrier validation. Classification gate diagnostics are distinct.

Sources/config/tests frozen intoStagePlan. Artifacts ignored, no commit/push/publication.
If NO_GO retain bestsource testMAE0.3611443531 and record failures without further
automatic architecture searches. If interrupted, preserve journal/partial artifacts;
do not retry/reset800s. Protocol changes require separate version and ledger.
