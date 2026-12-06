# Sample2019 / GSE114002 / GSM3130436

Reviewed 2026-11-30 for local research use, decision LOCAL_USE.

Sample PJ, Wang B, Reid DW et al. Human 5′ UTR design and variant effect
prediction from a massively parallel translation assay. Nature Biotechnology
37, 803–809 (2019), DOI https://doi.org/10.1038/s41587-019-0164-5.
Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/
Source accession: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002
Sample: GSM3130436, egfp_unmod_2, one unmodified-U eGFP replicate.
Data: https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130436/suppl/GSM3130436_egfp_unmod_2.csv.gz

GEO disclaimer https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html says NCBI
places no restrictions on use/distribution of GEO data, while noting possible
submitter claims and that NCBI cannot provide unrestricted permission for
third-party rights. Download policy:
https://www.ncbi.nlm.nih.gov/geo/info/download.html . This is evidence for
local public-data research, not a declaration that the dataset is CC0 or that
weights or a redistributed dataset have been cleared for commercial release.
No accession-specific restriction was identified in the public metadata reviewed.
Keep LOCAL_USE until a separate release review. Retain attribution.

The authors' software repository uses GPL-3.0. No author software or weights
are imported/copied; this independent adapter reads the public GEO CSV only.
The paper's publication license is not assigned to this dataset or our model.
Raw and prepared tables and trained model files stay in ignored local caches.

Pinned payload: 32,042,743 bytes, SHA256
0a067d1a053bd39ccdd12515205138fcd2365e703a01292e8dc40cc78188d85f.

Labels are measured/fitted mean ribosome load (`rl`), not clinical outcomes.
Require total >=100, finite rl in [0,11], 50 directional ACGT bases followed
by exact CDS context ATGGGCGAA. Model input is the 50 random upstream bases;
ACGT is an explicitly recorded DNA spelling of RNA. No reverse complements,
replicate pooling or chemistry pooling. Constant upstream/CDS context is not
part of the learned 50nt input. Own hash80/10/10 split, not the paper's
read-count-ranked official evaluation. Full raw ingestion inspects labels
for QC; prepared test is omitted by default and not read by training.
