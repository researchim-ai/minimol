# Castillo-Hair2024: fresh-only model training

Reviewed 2026-12-06. This extends the acquisition/transfer-only scope of
`CastilloHair2024_RNA_Source_Review_v1.md`; it does not change that historical run.
The author data record https://zenodo.org/records/11398662 explicitly declares
CC-BY-4.0: https://creativecommons.org/licenses/by/4.0/ . Attribution:
Castillo-Hair et al., Nature Communications 15,5284 (2024),
https://doi.org/10.1038/s41467-024-49508-2 and
https://doi.org/10.5281/zenodo.11398662 . No author endorsement.

This training stage uses only development-group rows from Fig S13/S14 CSVs:
126,595 TRAIN and 31,612 validation examples, processed experimental mean
ribosome load for exact directional 25/50 nt fully random-end sequences,
HEK293T/eGFP/unmodified U per study. N25 uses author MRL_avg; N50 uses MRL.
No author code or weights are loaded. Both models start from fresh Xavier
initialization in our code; no Sample2019 data, teachers, pretrained weights,
transfer-evaluation labels or future-test labels enter the fit.

CC-BY permits adapted uses subject to its attribution and notice conditions.
Keep the source attribution, transformation description and license link with
any derivative dataset; raw/derived data are not relabeled Apache-2.0.
The owner's Apache-2.0 choice applies to new own weights when separately
packaged and reviewed, not to the underlying data or earlier LOCAL_USE RNA
weights. This experiment performs no public upload and does not itself mark
new weights as release-ready. The original source review's checksum and
assay-context limitations continue to apply.
