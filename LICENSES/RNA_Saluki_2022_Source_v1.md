# Saluki stability data: source terms and scope

Recorded 7 December 2026. Data: CC-BY-4.0, with attribution and indication of
transformations. Own newly trained Minimol tensors: Apache-2.0 by project-owner
choice; this does not relicense source data. No author endorsement is implied.

Original study: Agarwal, V. & Kelley, D. R. (2022), *The genetic and biochemical
determinants of mRNA degradation rates in mammals*, Genome Biology23:245.
https://doi.org/10.1186/s13059-022-02811-x

Original dataset: https://zenodo.org/records/6326409 . Its public API records
`metadata.license.id = cc-by-4.0`; cached in
`artifacts/rna_multitask_v1/metadata/zenodo6326409.json`.
The18.8GB original archive, author code and author weights were not downloaded.

mRNABench/MorrisLab redistributions also explicitly state CC-BY-4.0 and identify
the original collection and its source. Preserve both attributions:

- https://huggingface.co/datasets/morrislab/rnahl-saluki-human ,
  revision `b2ed8742f21349b293759db554534bf170759251`;
  file SHA256 `0801a85464e57574cbd179e7ef1a84a7c09798bd8a673507f49713ba8856a0ed`.
- https://huggingface.co/datasets/morrislab/rnahl-saluki-mouse ,
  revision `032d07a948794118bdacf282a1d9e075c530f40f`;
  file SHA256 `0b91c1d94eb1636c42884f3e893cff657e22ed836ba79a5e423a09746660c100`.
- mRNABench: https://github.com/morrislab/mRNABench . Attribution only: no code
  from this upstream repository was imported or executed.

Targets are the distributed **first PCA component of aggregated half-life
measurements**, separately for human and mouse. They are not hours, individual
cell-specific half-lives, clinical outcomes, or MRL. The cards describe39human
and27mouse transcriptome-wide source datasets. Per-experiment labels and cell
identities are not present in the two distributed scalar-target tables.

Intended transformations: annotated complete-codon and binary-splice input QC;
joint connected exact-region and casefold gene-symbol partitions; full observed
region binned trimers, in-frame codon frequencies and splice-location densities;
TRAIN-only per-species normalization. Casefold symbols are a conservative proxy,
not comprehensive orthology or sequence-homology control. This is not the original
Saluki benchmark split or a comparison against original Saluki model predictions.
Any future weights/card must retain the actual fitted cohort, split and result.

Paths and pinned download URLs are recorded in the data access manifest. Raw
data and numerical artifacts remain excluded from Git. No public upload is
performed by acquisition, training or packaging.

The separately inspected `translation-efficiency-human` card declares `unknown`.
Only its metadata were acquired; its numerical data are not used in this pilot.
