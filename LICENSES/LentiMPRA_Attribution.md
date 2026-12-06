# lentiMPRA data attribution

Agarwal, V., Inoue, F., Schubach, M., Penzar, D., et al.
“Massively parallel characterization of transcriptional regulatory elements.”
Nature (2025). https://doi.org/10.1038/s41586-024-08430-9

Author model-training tables are obtained from
https://github.com/autosome-ru/human_legnet/tree/5fc18557bbc86d61b3ba30418131c10e4a664dc9/datasets/original.
The author experimental-data deposit at https://zenodo.org/records/8219231
declares Creative Commons Attribution4.0:
https://creativecommons.org/licenses/by/4.0/.

Coordinate files: ENCODE ENCFF631LHA, ENCFF774DYO and ENCFF971UBA, assemblyGRCh38.
ENCODE released-data use/citation policy:
https://www.encodeproject.org/about/data-use-policy/
https://www.encodeproject.org/help/citing-encode/.

Minimol transformations: distinguish measured constructs from artificial RC
augmentation, remove verified vector adapters, preserve orientation measurements,
derive measured orientation-pair averages while retaining supplied targets for
audit, join coordinates, group overlaps/exact/RC duplicates, and assign explicitly
documented chromosome holdouts. The prepared split and corrected pair-target view
are Minimol's processing; no original source file is overwritten.

Downloaded and prepared data remain gitignored local research caches. The
registry's LOCAL_USE/no-redistribution setting describes this project's current
workflow; it does not replace or narrow the original CC-BY4/ENCODE terms.
