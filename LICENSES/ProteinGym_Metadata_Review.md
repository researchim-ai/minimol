# ProteinGym: metadata review, 3 December 2026

Decision: **METADATA_REVIEW_ONLY / REVIEW_REQUIRED**. No DMS payload was downloaded,
no assay was selected for fitting and no model was trained by this review.
The existing `proteingym.dms` catalog entry is intentionally not promoted.

Primary sources inspected:

- Official repository: https://github.com/OATML-Markslab/ProteinGym
- Repository software license: https://github.com/OATML-Markslab/ProteinGym/blob/main/LICENSE
- Official Hugging Face dataset, linked by that repository:
  https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1
- AWS data registry: https://registry.opendata.aws/proteingym/

The repository identifies its project license as MIT. The AWS data registry also
lists MIT for its distributed ProteinGym data. Neither statement is substituted
for review of the particular originating assay, its attribution and any separate
upstream conditions before a public/commercial release.

The public HF API returned revision
`1ea2aa10a328cc085b64328e790c54755fe32b10`. It lists five parquet shards under
`DMS_substitutions`, one DMS indel shard, and separate clinical substitutions/indels.
This review fetched repository metadata only, not those shards. There are no
payload SHA256 pins yet; a revision ID is not a checksum of locally verified bytes.

HF describes DMS columns `mutated_sequence`, `target_seq`, `mutant`, `DMS_score`,
`DMS_score_bin`, `DMS_id`. Its storage partition named `train` is not automatically
an admissible supervised train split for our evaluation. Preserve assay identity,
original transformations/direction, duplicates, multi-mutations and official CV
protocols. Clinical pathogenicity labels are different targets and are not mixed
with experimental fitness. Do not use clinical source records for an initial pilot.

Next admission gates: select a measured nonclinical assay and its original paper;
review that assay's conditions; acquire only the necessary bounded payload with
revision/size/SHA pins; verify reference and mutation reconstruction; define the
within-assay versus protein-family-transfer claim explicitly; freeze splits,
matched baseline, primary metric and compute budget before fitting. A one-protein
pilot cannot establish heldout-protein generalization.
