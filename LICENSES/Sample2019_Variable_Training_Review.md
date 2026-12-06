# Sample2019 variable RNA: bounded local model training

Reviewed2026-12-03. Continuation of Sample2019_Variable_Length_Review.md for the
same SHA-pinned GEO payload and local research task. Source conditions and
submitter-rights caveats remain. Local experimental training does not establish
redistribution, commercial-use or model-release approval. No data/weights are
being published. Generic fixed50nt Hub assembly remains blocked for this source.

Data: GSM4084997, SHA256
067dafb970278953cad66c5e5caa0cd97e235cef04f5aff36b2d32bfffa1e36c.
Primary source: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4084997
GEO terms: https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html
Study context: https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/

Only the previously reviewed random TRAIN partition is fitted. Human labels
are excluded from fit, target normalization, calibration and checkpoint choice.
Experimental processed MRL,25..100nt inserts,HEK293T/eGFP; unmodified chemistry
inferred from study methods,not explicit sampletag. Same study, not independent
laboratory replication. Derived suffix groups are not gene/transcript IDs.

Both architectures are independently written PyTorch source. The large
masked100nt reference uses published mathematical architecture facts as
inspiration, not imported GPL notebook functions or author weights. Read-only
cached author notebooks remain ignored. No additional external payloads acquired.

MaskedGated30081params and maskedOptimus-style714681params, fresh seed11/29/47,
matched Adam/MSE/30epochs and batch chosen using synthetic timing only. Fixed
source/data/runtime/experiment identities are recorded before study training.
Evaluation locks all six completed models before opening test/human tables.
No guarantee of superiority, paper-exact split, clinical utility or release.
Negative results and all seed variants must be preserved; no best-seed promotion.
