# Own full-context RNA weights: exact scope

7 December 2026. Project-owner Apache-2.0 preference applies to the three fresh
Minimol region-CNN tensors produced under `configs/research/mrna_context_v1.json`.
No external pretrained/model weights are incorporated. The original source data
remain CC-BY-4.0 with the attribution recorded in
`LICENSES/RNA_External_2022_Source_Review_v1.md`.

Training source: morrislab/mrl-sugimoto, revision
4d7404895e8ca1143d769e7f445972bf7ef4b51d; Sugimoto and Ratcliffe2022,
doi:10.1038/s41594-022-00819-2. Transformations: observed complete-codon annotation
QC; connected gene/exact-region partitions; full-region binned-trimer encoding.
Only TRAIN6488 numerical targets fit the weights/normalizers; VAL1450 selects
epochs. TEST1340/941groups is assessed once after all predictions were persisted.
Public source preview exposure is disclosed, with those genes forcedTRAIN.

The learned tensors, normalizer and inference-only bundle are local research
candidates. No raw target table, optimizer state, PERSIST measurements, old RNA
weights or author code are part of the tensor package. The 20,633-parameter
single model and 61,899-parameter fixed three-seed mean share these same tensors.
Publication remains a separate explicit action. No author endorsement, clinical
validation, original-paper benchmark reproduction or cross-laboratory confirmation
is claimed. Code, raw data and own tensors retain separate license records.
