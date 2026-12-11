# MegaScale curated measured-stability expansion

Source: RosettaCommons/MegaScale, pinned revision
`f27fb1f61a7e835a1c05aa7fd3c2ea9fbbdf8508`, configuration `dataset3`.
https://huggingface.co/datasets/RosettaCommons/MegaScale
The distributor's dataset card explicitly declares **CC-BY-4.0**.
Preserve attribution, licence link and description of transformations:
https://creativecommons.org/licenses/by/4.0/ .

Tsuboyama, K., Dauparas, J., Chen, J. et al. *Mega-scale experimental analysis of
protein folding stability in biology and design*. Nature620,434–444(2023).
https://doi.org/10.1038/s41586-023-06328-6 . Original deposit:
https://zenodo.org/records/7992926 (CC-BY-4.0). The authors request registration
of use; no registration/message/form submission was performed.

Exact direct URL, bytes, local path and SHA-256 are in
`configs/data/megascale_expansion_v1.json`. Only the curated numerical Parquet is
acquired: no author code, structures, pretrained weights or raw sequencing.
No assertion that the distributor's storage split is a fair evaluation split.
Its separate `dataset3_single` derived split contains repeated rows in the card's
examples; those files are not used in this expansion.

Initial transformations: input-only reconstruction/deduplication, reference/cluster
overlap checks against the64 previously used ProteinGym contexts, then frozen
reference-group roles. Numerical ddG/dG must retain their own sign/meaning;
do not silently substitute absolute dG for mutation effects. New TEST targets
must not be requested for training or development. Mixed Parquet files do not
provide byte-level label isolation merely through column/filter selection.

Eligible future own weights may use Apache-2.0 separately; this does not relicense
original data. All downloaded/prepared tables remain local and Git-ignored.
No public upload is part of this workflow. The new cohort remains the same study,
not an independent-laboratory confirmation.
