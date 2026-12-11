# Mycena development sources and recorded notices

Recorded 8 December 2026. Data are local research/development assets, not bundled
with source code or model weights. Mycena is validation only; the separately
reserved Pseudomassariella assessment source remains unopened.

## Packed publisher corpus

HuggingFaceBio Carbon-A training bucket, source
`train/fungi/seq_fungi_part8_sub15.parquet`, upstream Xet ID
`f44c21572ff7117179506df2eda72c9e7b0a2b3bb0021fe1de961d45ee7041b7`.
The publisher training README declares Apache-2.0; its snapshot and attribution
are recorded in [Carbon_Training_Data_v1.md](Carbon_Training_Data_v1.md).
The local source SHA256, direct URL and path are in the standalone data manifest.
It is the publisher's TRAIN, even though we reserve it for our development.

## Original reference assembly

NCBI RefSeq **GCF_014461135.1 / ASM1446113v1**, Mycena indigotica,
strain 171206Taipei; submitter Academia Sinica. BioSample SAMN14825421;
GenBank project PRJNA623720 and RefSeq project PRJNA670760.
Original FASTA/GFF/assembly-report bytes were fetched over HTTPS and verified
against publisher MD5 plus locally computed SHA256. These direct NCBI assets
are recorded under NCBI's policy, separately from the packed release license.

[NCBI Molecular Data Usage policy](https://www.ncbi.nlm.nih.gov/home/about/policies/)
states that NCBI itself imposes no use/distribution restrictions on molecular
database data, while original submitters may retain intellectual-property claims
which NCBI does not transfer or adjudicate. Retain the source/submitter attribution
and NCBI disclaimer; do not describe the original submitted assembly as blanket
CC0 or automatically relicense it as Apache-2.0.

Reference annotations are computational/submitted gene models, not experimentally
verified truth for every base. Partial features, exceptions, phase metadata and
strand/coordinate conventions remain explicit in derived development targets.
No original NCBI assets are redistributed by this change.

Phase semantics follow the [GFF3 specification](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
and [NCBI GFF3 documentation](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/).
The local phase export is distinct from a complete-gene annotation benchmark.
