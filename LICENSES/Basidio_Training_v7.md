# Basidiomycota TRAIN expansion: sources and notices

8 December2026. Three HuggingFaceBio Carbon-A TRAIN Parquet snapshots are
recorded in `configs/data/gene_basidio_downloads_v7.json`, with exact URLs,
local paths, sizes, ordinary SHA256 and upstream Xet IDs. These files mix
taxonomic groups. Only preassigned Agaricomycetes rows enter our prepared TRAIN;
do not treat the whole files as single-clade datasets.

The publisher training README declares Apache-2.0. Its source snapshot and
attribution are recorded in [Carbon_Training_Data_v1.md](Carbon_Training_Data_v1.md).
Retain HuggingFaceBio and RefSeq-derived provenance. Own research checkpoint
weights remain Apache-2.0; no original data are bundled or publicly uploaded.

Original reference used to validate the ±2 case: NCBI RefSeq **GCF_000300555.1**,
Agaricus bisporus var. burnettii JB137-S8, accession **NW_006763336.1**. E-utilities
mapping receipts, original GFF/assembly-report/checksums and one exact-coordinate
FASTA window are in `data/raw/basidio_signed_code_ref_v1/`. Publisher GFF MD5 and
local source SHA256 were verified. These direct NCBI assets are audit references,
separate from the publisher packed-data license, and are not redistributed.

The [NCBI molecular data policy](https://www.ncbi.nlm.nih.gov/home/about/policies/)
places no NCBI-imposed restrictions on molecular-data use/distribution while
not transferring or adjudicating original-submitter intellectual-property rights.
Retain NCBI/submitter attribution and disclaimer; do not blanket-relicense the
original submitted assembly as CC0 or Apache-2.0. Reference annotations are not
experimental truth for every nucleotide.

New codes ±2 were independently checked against the original CDS union before
normalization. The adapter retains the raw signed values and validates raw!=0
against publisher gene_ratio for every selected row. Magnitude is not interpreted
as a class, phase or overlap count. Unsupported codes still fail validation.

Mycena/Coccidioides development labels do not enter TRAIN. Pseudomassariella and
the additional Desarmillaria assessment source remain metadata-only; their labels
are not acquired or used in the training/selection process.
