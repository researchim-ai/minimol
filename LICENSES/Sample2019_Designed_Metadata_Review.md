# Sample2019 designed library: metadata review only

Reviewed 2026-12-02. Decision **REVIEW_REQUIRED**, adapter metadata_only.
No experimental payload, target labels, third-party weights or annotation table
has been downloaded or scored in this stage. This is not a training-ready source.

Primary accession: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130443
Series: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002
Metadata: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE114nnn/GSE114002/soft/GSE114002_family.soft.gz
The pinned compressed SOFT metadata and extracted fields are in
`artifacts/rna_confirmation_v1/target_metadata/`. The SHA in the catalog version
identifies metadata, **not** the unacquired experimental CSV.

Primary metadata identifies an eGFP designed 5UTR library and HEK293T cells,
with processed mean-ribosome-load data. It names the supplementary file
GSM3130443_designed_library.csv.gz. The series distinguishes human/truncated UTRs,
SNVs and algorithmically engineered sequences. This is a different sequence
mixture in the same study, not independent-laboratory replication.
Do not call every row human or infer cohort labels from sequence motifs.
Chemistry, exact CDS context and raw table schema still need explicit verification.

GEO terms: https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html . Submitter-rights
caveat remains. Payload revision/size/SHA, source-specific restrictions and
cohort-annotation rights have not been completed. No CC0/Apache/commercial model
release approval is granted by this metadata review.

A read-only GitHub tree inventory was obtained for author commit
`d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe`. It identifies human notebooks and an
SNV phenotype CSV (Git blob SHA1 70042a5e74aa3022246a88d6670ef89b2ca3adeb),
not a verified mapping of all GEO rows into benchmark cohorts. Those files were
not downloaded or executed here. The repository's GPL-3.0 notice must not be
silently reassigned to Apache; annotation data need their own review.

Before evaluation: freeze model identities and protocol, acquire/pin only the
reviewed payload, audit columns/lengths/read-depth/label definition before model
outputs, obtain authentic cohort/reference/gene mapping, audit exact/Hamming1
and biological-family overlap against all prior source inputs, and then score
without target fitting/calibration. Already viewed 840/rank20k and development
validation are not a fresh final test. Publication is not authorized.
