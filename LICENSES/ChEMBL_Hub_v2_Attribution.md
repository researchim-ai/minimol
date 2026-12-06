# ChEMBL Data Hub v2 addition

The new source entry `chembl.egfr_ic50_5736995` uses ChEMBL37
(doi:10.6019/CHEMBL.database.37), target CHEMBL203 and assay CHEMBL5736995.
Primary terms evidence remains https://www.ebi.ac.uk/chembl/ and the v1 review
`ChEMBL_Hub_Snapshot_Attribution.md`. The new entry remains LOCAL_USE; no data
or weights are published and no model-weight licensing conclusion is made.

Metadata-only discovery inspected the full fixed18381-activity population,
without numerical activities in selection. The chosen assay supplied975
equality/nM IC50 rows. Source activity/document identifiers and the full assay
description are retained in the ignored snapshot, with before/after release
checks. Do not pool these IC50 measurements with Ki/Kd or other assays.

Assay context includes alternative ATP/enzyme settings without row-level
assignment. Some entities have differing repeated measurements. Preparation
quarantines conflicting train records without changing evaluation rows; this
does not declare those experimental records erroneous. The model is a known
target development baseline, not a general protein-affinity or clinical model.
