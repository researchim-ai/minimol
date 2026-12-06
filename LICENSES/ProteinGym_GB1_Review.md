# Narrow GB1 training-data review — 3 December 2026

Decision: LOCAL_USE for the specific nonclinical experimental assay
`SPG1_STRSG_Wu_2016`, subject to exact version/checksum and reconstruction checks.
This does not approve the whole ProteinGym catalog or public model/data upload.

Official processed distribution, linked by the authors' ProteinGym repository:
https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1
Revision: `1ea2aa10a328cc085b64328e790c54755fe32b10`.
The MIT distribution statement is recorded by https://registry.opendata.aws/proteingym/ ;
software terms: https://github.com/OATML-Markslab/ProteinGym/blob/main/LICENSE .

Original experiment: Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R (2016),
Adaptation in protein fitness landscapes is facilitated by indirect paths,
eLife5:e16965, https://doi.org/10.7554/eLife.16965 .
Full text and license: https://pmc.ncbi.nlm.nih.gov/articles/PMC4985287/ .
The article is under Creative Commons Attribution. Retain the authors/source
attribution and source transformations in every resulting research card.
Supplement1 DOI10.7554/eLife.16965.024 contains profiled experimental fitness;
supplement2 DOI10.7554/eLife.16965.025 contains imputed missing variants and is
not an eligible measured-label source. No supplement2 data are acquired.
Single-substitution values include the paper's earlier-study rescaling; do not
claim every row is an independent replicate or a direct Kd measurement.

Selected official HF shard: DMS_substitutions/train-00004-of-00005.parquet,
22805360bytes, publisher LFS SHA256
`aba5c14a7a9b2abdf90ced45ea5aa9140e5726237ef47825294d08e7b7bc2cef`.
Use a temporary download capped at this exact size and verify SHA before parsing.
Retain only rows matching the assay; discard the temporary mixed-assay shard.
No clinical shards, author model weights or author training code are downloaded.
Expected official mutant table:149360 distinct variants, excluding WT. The paper's
149361 profiled variants includes WT. This difference was checked before fitting:
the initial149361 import gate rejected the download, then the official reference
at commit144fe22b07dfaeec2b366f2346203a9838a55b4c confirmed149360. Reference CSV SHA256
a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308 is checked at download.
Fail if source/QC contradicts that count or mutation/reference reconstruction. Labels remain in their exact
processed DMS_score units, with no silent log/clip/imputation.

Scope: within-one-protein supervised fitness prediction with blocked amino-acid
contexts. This is not heldout-protein generalization, a ProteinGym official CV
leaderboard result, a therapeutic efficacy score or clinical guidance.
