# ChEMBL single-assay Data Hub snapshot

Reviewed 30 November 2026 against the primary homepage:
https://www.ebi.ac.uk/chembl/ explicitly links the data to CC BY-SA 3.0.
Release documentation: https://chembl.gitbook.io/chembl-interface-documentation/downloads
Release DOI: https://doi.org/10.6019/CHEMBL.database.37
API status returned `ChEMBL_37`, release date `2026-05-01`.

First connector scope: EGFR target CHEMBL203, binding assay CHEMBL679944,
IC50 equality measurements in nM. The bounded snapshot retains original activity,
assay, document and target identifiers, source URLs and a local hash. Exclude
upstream quality flags and unsupported molecular structures with explicit counts.
Do not combine IC50/Ki/Kd, censored inequalities, targets or assays as equivalent
labels. The first baseline is ligand prediction for one known target, not a
protein-conditioned generalization model; protein sequence is not invented.

Citation: ChEMBL37 and the original document identifiers retained in the source
activity records; ChEMBL citation page identifies Zdrazil et al., NAR2023,
doi:10.1093/nar/gkad1004. Further source-specific attribution remains attached.

Hub status is conservative LOCAL_USE. The connector does not grant unrestricted
redistribution of source/derived tables, make a legal conclusion about model
weight licensing, or publish data/weights. Raw, processed and learned artifacts
stay ignored. The older frozen `LICENSES/data_registry.csv` is unchanged: this
review applies to the new explicit single-assay hub entry, not all legacy recipes.
