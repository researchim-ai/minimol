# Source notices for the five Apache-2.0 own-weight configurations

The project owner selected Apache-2.0 for our own trained parameter tensors.
The exact licensed configurations and tensor hashes are listed in
configs/rights/model_weights_v1.json. Full terms: LICENSE-WEIGHTS.
Source dataset terms below remain separate. No public upload has been performed.

## Solv

Sorkun MC,Khetan A,Er S. AqSolDB. Scientific Data6,143(2019),
https://doi.org/10.1038/s41597-019-0151-1 ;author deposit
https://doi.org/10.7910/DVN/OVHAW8 (CC0-1.0).
TDC Solubility_AqSolDB distribution declaration CC BY4.0:
https://tdcommons.ai/single_pred_tasks/adme/#solubility-aqsoldb .
Changes:own scaffold/connectivity development split,21TRAIN rows removed for
validation connectivity overlap,TRAIN-only scaling,learned regression recipe,
declared invalid/>256atoms fallback. No endorsement implied.

## BBB

B3DB authors, https://github.com/theochem/B3DB ,commit
75dab1cc607bb7a03f3de5c576cffd223e767844,explicit author materials/data CC0-1.0.
Changes:shared classification/logBB family split,invalid exclusion,external
family reservation,own neural architecture/weights. Candidate probabilities
are not clinical permeability guarantees. Optional calibration is development
evidence only and does not change current default deployment.

## GB1

Wu NC,Dai L,Olson CA,Lloyd-Smith JO,Sun R(2016).
Adaptation in protein fitness landscapes is facilitated by indirect paths.
https://doi.org/10.7554/eLife.16965 ,publisher CC BY4.0;
profiled supplement1 DOI10.7554/eLife.16965.024,not imputed supplement2.
ProteinGym official distribution https://registry.opendata.aws/proteingym/
declares MIT;HFprocessed revision1ea2aa10a328cc085b64328e790c54755fe32b10
has no license field in cardData. See exact source-specific review.
Changes:single-assay extraction,WT exclusion,sequence reconstruction,own blocked
context split,TRAIN-only target transform,own network/ranking loss and fixed
ensemble. Scores are processed assay fitness,not Kd/probabilities/clinical effects.

## Shared scientific notice

Solv and newGB1 have scoped gains against matched local controls on consumed
archives;not official leaderboard/heldout-study SOTA. BBB primary gain is not
confirmed. Dataset declarations do not blanket-clear other source/clinical
materials. Retain source-specific model cards,versions,transformations and
license links. Apache-2.0 applies to the listed own tensors; it does not
relicense source datasets, third-party weights or third-party code. Historical
license-not-selected statements are superseded by this owner decision.
