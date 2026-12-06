# SHARPR measured count data

Ernst J, Melnikov A, Zhang X, Wang L, Rogov P, Mikkelsen T, Kellis M.
Genome-scale high-resolution mapping of activating and repressive nucleotides in
regulatory regions. Nature Biotechnology34:1180–1190(2016).
https://doi.org/10.1038/nbt.3678 . Author portal:https://ernstlab.github.io/SHARPR/ .
GEO accession:GSE71279.

Only the publicly supplied Scaleup_counts_sequences.zip was downloaded. It contains
experimental sequence/design/count tables andREADME, no SHARPR Java application,
source software or pretrained networks. An application license is not imported as
a data license. NCBI adds no use/distribution restriction, while submitter rights
may apply:https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html . No explicit CC-BY
claim is made for these supplementary tables. Current workflow is local research
only, no redistribution/publication/commercial rights assertion. Retain citation;
review source-specific terms separately before packaging data or a release.

Transformations: keep available145bp constructs (do not reconstruct missing tiles),
connect overlapping295bp parents and exact/RC identities, chromosome holdouts,
Gosai metadata-only cross-length exact/RC containment audit, DNA>=20QC without
positive-RNA filtering, pseudocount1RNA/DNA logratio averaged across2replicates.
Depth normalizers are fitted only on train eligible constructs per library/context.
This is Minimol processing, not exact publishedSHARPR score reproduction. No inferred
nucleotide scores used as direct activity labels. All data stay gitignored.
