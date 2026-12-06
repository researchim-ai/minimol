# Own model weights: Apache-2.0

The project owner's selected default license for Minimol's own trained parameter
tensors is **Apache License 2.0**. The full text is in `LICENSE-WEIGHTS`.
This decision does not upload or publish any files.

The first concrete licensed set contains these five inference configurations:

- Minimol-Solv single and fixed three-seed ensemble.
- Minimol-BBB B3DB single.
- Minimol-GB1 rank-trained single and fixed three-seed ensemble.

Their exact source manifests and tensor SHA256 identities are listed in
`configs/rights/model_weights_v1.json`. The ensembles contain the same own
member tensors, not additional third-party pretrained models.

This license covers our own trained tensors, not the underlying datasets,
third-party pretrained weights, external code or other third-party materials.
Source-specific attribution, license declarations and preprocessing notices
remain in `docs/Model_Release_Notices_v1.md` and the referenced source reviews.
Choosing Apache-2.0 does not clear unrelated historical datasets or remove
existing source-rights holds. New candidates use this default after their own
source-specific review; this manifest is not a blanket distribution manifest.

Current license metadata supersedes historical "weight license not selected"
statements in archived model cards and preview versions. Numerical weights,
evaluation results, scientific limitations and source terms are unchanged.
Solv and GB1 gains concern consumed archives; BBB gain remains unconfirmed.
