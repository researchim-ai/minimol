# Carbon training data: recorded publisher terms and source notices

## Carbon-A packed training corpus

- Publisher/source: HuggingFaceBio,
  <https://huggingface.co/buckets/HuggingFaceBio/Carbon-A-training-data>.
- The fetched **training bucket README declares Apache-2.0**. This applies to
  this publisher's training-data release; do not silently substitute the model
  license for a missing dataset declaration elsewhere.
- Card snapshot: `data/raw/carbon_training_catalog_v1/carbon_a_README.md`,
  SHA256 `8ab6daa8e11c2c2baa0a2257c90e7be2df7de563ec6188badde927665774ba9e`.
- Retain the publisher attribution, RefSeq-derived data provenance and this
  source record. No assertion is made that these packed windows include original
  full transcripts or that the evaluation sets are novel independent holdouts.
- The standalone earlier yeast FASTA/GFF notices remain unchanged; this new
  training-release declaration does not rewrite those previous source records.

## Carbon-X / FineDNA

- Publisher/source: Ben Allal et al., *FineDNA* (2026), HuggingFaceBio,
  <https://huggingface.co/datasets/HuggingFaceBio/FineDNA>.
- Pinned dataset revision: `e918c3649ffc614684d10e46e1eb5ba41170e7f9`.
- Card declares Apache-2.0 and explicitly retains the licenses/terms of the
  third-party sources used by its mid-training configurations. Record those
  component conditions when acquiring a mid-training source; the release-level
  license is not an override of upstream conditions.
- Card snapshot: `data/raw/carbon_training_catalog_v1/finedna_README.md`,
  SHA256 `a7cf5f42f5cc1474e9448996e2e610b04606d4c330b16d2d871cc4f5d0f822dd`.
- The downloaded pilot is only the `sft_sequence_analysis` TRAIN file. It is not
  a download of all mid-training components, all SFT domains, or RL examples.

The exact local paths, direct URLs, byte sizes and content SHA256 values are in
`configs/data/carbon_training_sources_v1.json`. The broader list of SFT file
pointers is pinned in `configs/data/carbon_training_plan_v1.json`. A bucket
`xetHash` identifies an upstream Xet object and is **not** treated as ordinary
file SHA256. The downloaded Carbon-A file has its own computed SHA256; FineDNA
also matched its publisher-provided LFS SHA256.

No raw data or third-party code/weights are published by this addition. No new
own weights are created, and the existing own-weight release policy is unchanged.
