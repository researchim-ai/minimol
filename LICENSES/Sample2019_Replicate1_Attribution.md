# Sample2019 eGFP unmodified replicate1: local evaluation review

Reviewed 2026-12-02, LOCAL_USE, no publication/redistribution/model-release approval.
Primary source: https://ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130435
Series: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002
Citation: Sample PJ et al. Human 5′ UTR design and variant effect prediction
from a massively parallel translation assay. Nat Biotechnol 37,803–809 (2019),
DOI https://doi.org/10.1038/s41587-019-0164-5.

GEO metadata identifies egfp_unmod_1, unmodified RNA, an eGFP 50nt randomized
library and cell type **HEK293T**. The series describes duplicates and a shared
randomized library: this is another experimental replicate of the same study,
not an independent laboratory/novel library by assumption. The replicate1 table contains exactly 50nt UTR-only sequences. CDS bases are
not present in this table; eGFP reporter identity comes from GEO metadata.
Do not append ATGGGCGAA or claim it was verified in these target bytes.
The original replicate2 table instead contains 50nt UTR plus 9nt CDS prefix.
No pooling of chemistry or reporter is authorized by this adapter.

Data only:
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130435/suppl/GSM3130435_egfp_unmod_1.csv.gz
63,726,742 bytes, SHA256
23bbd468ff6c6905f11e7dfdd7509601730e0f99c8ad2a78f37f3dfe99c31719.
Public source downloaded to ignored cache; the compressed bytes were pinned
before label parsing or target-metric evaluation.

Terms reviewed: https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html . GEO
places no restrictions itself but retains a submitter-rights caveat and does
not grant unrestricted third-party permission. No accession-specific restriction
was identified in the metadata reviewed. This is local research/evaluation
permission, not CC0, commercial model-release clearance or a new Apache grant.
No author software or weights imported, executed or copied; no GPL program code
is incorporated. Preserve attribution; keep CSV/Parquet/weights ignored.

Correction to historical metadata: original GSM3130436 metadata also specifies
HEK293T (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130436).
The frozen v1 adapter used the coarser string HEK293 in saved contracts/cards.
Do not silently rewrite those hash-pinned artifacts or treat HEK293/HEK293T
as generally interchangeable. This exact-source mapping is explicit in the
new transfer plan; the target records use HEK293T. A future corrected training
contract needs a new version. Historical metrics remain measurements on the
same actual source bytes, not experiments on a different cell line.
