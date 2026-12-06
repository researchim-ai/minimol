# Basset features → compact GatedReg

The user authorized returning development to the compact915375parameter GatedReg
and transferring the benefit of pretraining. This experiment tests an unchanged
student architecture; it does not claim a guaranteed quality improvement.

## Data and teacher

Use the existing `malinois_array_v1` train partition only for feature transfer.
The teacher restores the raw published Basset-family parent's conv1..3/linear1
weights through the already-audited name/shape mapping. The task branches are
deleted. Teacher features are the mean of the1000 shared post-ReLU activations
from the600bp construct and its full reverse complement. No MPRA-fine-tuned
Malinois predictions or task heads are evaluated as feature targets.

The constructor currently reads the published Malinois artifact for compatible
class/hyperparameters before replacing all evaluated weights with parent weights.
The teacher is frozen and always in evaluation mode. Exact parent pretraining
data/split provenance remains unverified; this is not proof of independent
teacher exposure. No new external dataset is downloaded. This transfers a
representation on our existing training sequences; it does not expand the corpus.

## Fixed protocol

1. A32update GPU pilot measures feature-fit throughput and verifies decreasing
   train-only probe MSE. The pilot encoder is discarded.
2. Admission projects two full feature epochs with35% runtime margin and
   eight fine-tuning epochs from measured historical GatedReg throughput.
   Limits: pilot150s, feature fit900s, fine-tuning1800s, reporting180s.
3. Fresh seed11 GatedReg encoder + temporary144→1000 projection learns standardized
   teacher features for two full train epochs. Target mean/std use4096 train rows
   selected by sequence hash; standard deviation is floored at0.05. MPRA labels
   are not used in the objective. A train probe is only a fit sanity check.
4. Export only the encoder. Discard projection and pretraining optimizer. Create
   GatedReg at seed11, restore encoder, and keep the original random location and
   scale heads. Fine-tune with the same L1+5assayKL+Brier objective, AdamW3e-4,
   batch128, canonical orientation, cosine60, patience12 and Brier selection as
   the existing successful GatedReg loss run. Stop after eight epochs.
5. Report inner-development MAE and calibrated Brier, plus uncalibrated Brier
   against the historical random-init GatedReg at the same eight fine-tuning
   epochs. Calibration uses only the established calibration partition.

Feature transfer adds compute: the comparison has equal supervised updates,
not equal total training cost. Do not compare an eight-epoch student against a
completed42epoch model as a causal initialization ablation. No official
validation/test is accessed; no automatic60epoch promotion is queued.

Artifacts: `artifacts/reg_gated_features_v1`. Budget inherits14896.343855seconds
after completed Basset rung24; no reset of the original R2 allowance.
All model/data artifacts stay ignored and local; no public release is performed.

## Implementation and checks

`scripts/train_reg_features.py` runs either feature transfer or fine-tuning.
`scripts/admit_reg_features.py` enforces the measured runtime gate.
`scripts/report_reg_features.py` reports the completed rung. Existing frozen
trainers are unchanged. Tests cover exact label-independence of feature training,
encoder-only transfer with untouched task heads, fixed deployment size, frozen
teacher/padding semantics, rejected non-train initialization, and bit-exact
interrupted/resumed fine-tuning.
