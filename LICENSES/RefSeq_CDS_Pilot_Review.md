# RefSeq CDS pilot: narrow local-use review

3 December2026. LOCAL_USE for the exact two reference assemblies and pinned
FASTA/GFF files below, not blanket redistribution/commercial clearance.
NCBI source policy: https://www.ncbi.nlm.nih.gov/home/about/policies/ . NCBI
provides public access to submitted molecular data; retain submitter/source
attribution and do not assume every externally submitted record is CC0.

Model-organism reference:
https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000009045.1/
Bacillus subtilis168, ASM904v1, chromosome NC_000964.3.
Second-species reference:
https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000011645.1/
Bacillus licheniformisDSM13/ATCC14580, ASM1164v1.

Only genomic FASTA and genomic GFF are acquired from the exact RefSeq assembly
FTP-over-HTTPS directories. The current publisher checksum manifest is SHA-pinned
before transfer and every selected file is verified against its publisher MD5;
local SHA256 pins are then recorded. No human/patient sequences or metadata,
author model weights or third-party gene-finder code are imported.

Labels are **reference CDS annotations**, including their computational curation
and possible errors, not independent wet-lab truth for every nucleotide. Both
strands are independent labels and may overlap. Preserve assembly/contig IDs,
1-based inclusive GFF conversion to0-based half-open spans, phase/source metadata,
unknown-base masks and any partial/circular-origin exceptions. Do not silently
clip annotation intervals. A nucleotide CDS classifier is not a full gene finder.

Define nonoverlapping train/validation regions and keep boundary-spanning genes
out of both. The second species can be a locked transfer assessment, not an
independent protein-family holdout or proof of universal annotation quality.
Thresholds/metric and budget must be fixed before model fitting. Carbon-A teacher
is not acquired or used in this pilot. Existing synthetic CDS F1 remains historical.
