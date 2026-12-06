# Basset transfer isolation experiment

## Rung24 result

Completed24epochs/100200updates; stage elapsed680.314741s, receipts verified.
Best inner-development macroMAE0.4330515535 at epoch22; last0.4349973015.
Relative improvement over rung8 is2.511%; validation gains have slowed while
training loss continues decreasing. Two worse final epochs do not prove a plateau.
The completed915375parameter GatedReg remains stronger at innerMAE0.3901613687;
the current4.107M model has10.993% higher MAE, with different objective/duration.
No independent test or direct new Malinois evaluation was performed.
Checkpoint preserved; no continuation queued. Remaining inherited14896.343855s.
Machine-readable summary: artifacts/reg_basset_rung24_v1/comparison.json.

## Authorized continuation to24epochs

Rung8 completed successfully: inner-development macroMAE0.4442057105,
versus0.5177988196 with fresh initialization at the same33400updates.
This is a single-seed14.21% reduction at8epochs, not a Malinois superiority claim.

User authorized continuation: `artifacts/reg_basset_rung24_v1` onGPU0.
Copies of last/best checkpoints and history preserve the original rung8 run.
Resume restores optimizer, RNG and loader state at8epochs/33400updates;
the cosine horizon remains60epochs, patience12, activity duplication OFF.
Only the interruption boundary changes to24epochs. Parent receipts verified.
The inherited remaining allowance is15576.658596s after charging312.942158s
for rung8; this job is capped at1800s. No automatic promotion beyond24epochs.
Compare final rung24 innerMAE and trajectory before allocating another run.

## Original eight-epoch protocol

19November2026. Public parent downloaded from URL in pinned author README:
https://storage.googleapis.com/tewhey-public-data/CODA_resources/my-model.epoch_5-step_19885.pkl
19,432,252bytes, ignored artifacts/basset_transfer_audit_v1/parent.pkl; hash and
source/license notes in provenance.json. Loaded with weights_only=True on CPU.
It is a tensor state_dict, without metadata documenting exact pretraining splits.
Do not claim verified teacher-unseen independent evaluation.

Read pinned author graph/data sources for audit only. Transfer matches names and
shapes:28state entries,3convolution blocks + linear1, including BN running state;
3567900learned parameters copied. Final branches stay identically random relative
to the fresh model at seed11. Total4107183params. No frozen layers.
Parent linear2/output entries excluded because they do not match target topology.
No downloaded graph/data code imported or copied into src.

Author sampler implementation uses max activity>=0.5 (threshold equality included),
duplicates each such example once, and doubles orientations. Independent masked
activity sampler implemented: only observed values trigger duplication, original
objects always retained; validation unaffected; generator checkpointable. It does
NOT itself double orientations: current wrapper uses stochastic full-constructRC.
Therefore it is partial recipe parity, not exact author data processing.

FIRST experiment changes initialization only: same600bp input, masked normalized
L1KL, AdamW3e-4, batch128, fullRC augmentation/averaging, innerMAE selection as the
fresh baseline. No activity duplication yet. Fresh seed11,60epoch cosine horizon,
stopafter8; max1800seconds. Active artifacts/reg_basset_rung_v1; inherited remaining
15889.6008seconds after charging fresh baseline318.1856seconds. No new budget.
Compare8epoch MAE against fresh baseline .51779882, not against differently trained
GatedReg as a causal control. No official test or author-validation access.

Three tests passed: transferred tensors and untouched heads exactly correct;
activity masks/threshold; bit-exact interrupted/resumed transfer training with
activity sampler. New versioned trainer/CLI leaves frozen previous code unchanged.
Next decision after rung8: if initialization helps, retain matched initialization
and test activity duplication in a separate run, comparing optimizer updates and
sample exposures as well as epochs. No automatic60epoch expansion or claims of
superiority. All rows/checkpoints remain local-use; no publication performed.
