# External full-mRNA measurements: recorded source terms and scope

7 December 2026. Data files are acquired, not released as part of the earlier
six-CYP data archive. These are additional datasets for the lab; their presence
is not independent confirmation of the frozen 25/50-nt HEK293T/eGFP RNA model.

## PERSIST-seq / Leppek et al. 2022

- Original study: https://doi.org/10.1038/s41467-022-28776-w . Leppek, Byeon,
  Kladwang et al., Nature Communications 13:1536 (2022), Barna/Das collaboration.
- Original sequencing accession: GSE173083. This is not Sample2019/GSE114002 or
  Castillo-Hair2024/Zenodo11398662.
- Redistribution: https://huggingface.co/datasets/morrislab/mrl-hl-lbkwk , revision
  `144d6d835fc59a6953a9c8f31b1ffc16a47dd04d`.
- Dataset card explicitly declares CC-BY-4.0 and attributes the CC-BY-4.0 original
  Nature Communications study. Preserve both original-study and mRNABench/Morris
  Lab attribution and describe transformations. No author endorsement is implied.
- 203 distributed full-mRNA records with ribosome-load and in-cell half-life
  targets; these are not 203 isolated random-end 50-nt eGFP UTR measurements.

## Sugimoto and Ratcliffe 2022

- Original study: https://doi.org/10.1038/s41594-022-00819-2 . Sugimoto and
  Ratcliffe, Nature Structural & Molecular Biology 29:871–880 (2022),
  isoform-resolved ribosome loading in kidney cancer.
- Redistribution: https://huggingface.co/datasets/morrislab/mrl-sugimoto , revision
  `4d7404895e8ca1143d769e7f445972bf7ef4b51d`.
- Dataset card declares CC-BY-4.0 and attributes the original CC-BY-4.0 study.
  Preserve original-study and mRNABench/Morris Lab attribution and preprocessing.
- 11,693 distributed transcript records; reporter and experimental context differ
  from the frozen synthetic HEK293T/eGFP assay. Do not equate the target calibration.

## Files, boundaries and exposure

Both Parquet objects were downloaded from exact HF revisions and checked against
upstream LFS SHA256 OIDs. Full row targets remain in the raw objects; input auditing
projects only sequence IDs, sequences and codon-start tracks. No target column is
numerically decoded by the audit and no model score is calculated.

During discovery, the public HF pages automatically displayed a few target examples.
This exposure is recorded explicitly; do not describe these candidates as strictly
blind. It was not used for a model fit, threshold choice or performance estimate.
A redistribution of Sample2019 (morrislab/mrl-sample) was examined as metadata only
and is not added as independent data or assigned a new license.

No new neural models, weight licensing decisions or public uploads result from
this source acquisition. Data retain CC-BY-4.0, not the project's Apache-2.0 code
license. Full transcripts/variable UTRs are retained without invented truncation,
reverse complementation or relabeling of cell/reporter/chemistry context.
