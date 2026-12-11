# Measured protein stability pilot — source notice

Tsuboyama, K., Dauparas, J., Chen, J. et al. *Mega-scale experimental analysis
of protein folding stability in biology and design*. Nature 620, 434–444 (2023).
DOI: https://doi.org/10.1038/s41586-023-06328-6

Original deposited data: https://zenodo.org/records/7992926 (v2_230420), explicitly
CC-BY-4.0: https://creativecommons.org/licenses/by/4.0/ . Attribution, licence
link and description of transformations must accompany reuse. The deposit asks
users to register use; no registration or third-party message was submitted.

This pilot uses the 64 Tsuboyama assays in the pinned **processed numerical
ProteinGym distribution**, not the entire original MegaScale collection.
Exact URLs, revision, cached paths, bytes and SHA-256 are in
`configs/data/protein_stability_v1.json`. ProteinGym declares MIT:
https://github.com/OATML-Markslab/ProteinGym/blob/main/LICENSE and
https://registry.opendata.aws/proteingym/ . The Hugging Face card alone does not
establish a licence. Preserve both original attribution and distribution notice.

Transformations: exact substitution reconstruction, deterministic reference-group
partition, physical mutation-context features, TRAIN-only target standardization,
and de novo supervised fitting. No author code, author weights, structures or
pretrained teacher were imported. Higher processed score indicates greater
stability; the pilot does not establish calibrated experimental delta-delta-G
accuracy on arbitrary proteins. This is proteolysis-based folding stability,
not GFP brightness, pathogenicity, binding or an in-vivo assay.

Eligible own trained weights: Apache-2.0, separately from original source data.
This does not relicense upstream tables. Data and weights remain local and
ignored by Git; no public upload is performed.
