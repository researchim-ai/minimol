# Tox21 original training panel: local research review

Reviewed 2026-12-01. Decision LOCAL_USE for the publicly downloadable NIH/NCATS
original Tox21 challenge TRAINING dataset only. This is not clearance to publish
weights or redistribute a curated dataset, and not a CC0 declaration.

Primary data and label semantics:
https://tripod.nih.gov/tox21/challenge/data.jsp
https://tripod.nih.gov/tox21/challenge/about.jsp
Official training archive link:
https://tripod.nih.gov/tox21/challenge/download?id=tox21_10k_data_allsdf&sec=

NIH copyright policy (general public-site information with third-party exceptions):
https://www.nih.gov/about-nih/frequently-asked-questions
The public challenge explicitly supplies training data to build prediction models;
1 means assay active, 0 inactive. No accession-specific restriction was identified
in the reviewed public challenge instructions. General NIH policy does not prove
that all third-party chemical/database rights are waived. Preserve LOCAL_USE and
attribution; separate review before any release. The NCATS disclaimer URL returned
403 through the browsing tool; no stronger rights conclusion is inferred from it.
The page's Public Domain Code heading is about software, not a dataset license.
No author software, LyChI/PCFP implementation, or external weights are imported.

Source: NIH/NCATS, EPA and NTP/NIEHS Tox21 challenge2014. See original challenge
sources and retain assay IDs, source row/sample names and endpoint semantics.
This panel consists of in-vitro pathway assay outcomes, not clinical toxicity,
human safety or drug efficacy. Missing/unusable/inconclusive labels are not zero.
No synthetic outcomes or predictions may substitute for absent measurements.

Only the original training archive is acquired. Original challenge test/final
files are not fetched. Our grouped train/calibration/validation/heldout split
inside the public training archive is a NEW DEVELOPMENT protocol, not the
original challenge split or an official leaderboard result. The internal heldout
is not materialized or scored during this stage. Ingestion reads original labels
for quality/conflict control, so it is not a never-inspected sealed source.

Raw archives, prepared tables, weights and private replay outcomes stay in ignored
local caches. The metadata-only full Tox21 and EPA ToxCast discovery entries retain
REVIEW_REQUIRED; this narrower review does not grant their import or use.
