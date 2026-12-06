# Sample2019 rank benchmark: source and implementation review

Reviewed 2026-12-02 for local research; no publication/redistribution approval.
Data: GSM3130435, the same pinned GEO CSV already reviewed in
[replicate1 attribution](Sample2019_Replicate1_Attribution.md).
No new experimental table or third-party model weights downloaded this stage.
The reviewed GEO/submitter conditions remain in force for fresh model training.

Author protocol evidence: pjsample/human_5utr_modeling, commit
`d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe`,
[training_MRL_CNN.ipynb](https://github.com/pjsample/human_5utr_modeling/blob/d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe/modeling/training_MRL_CNN.ipynb).
Notebook SHA256 `c0910309874b849f773a37e90a672b52f63955d7581245369d65bff62ffd9452`.
The repository declares GPL-3.0. A read-only notebook snapshot is cached in
ignored artifacts/source_review for audit, with source URL/hash/license recorded.
It is not executed, imported, or vendored into the Apache application.
No author expressive program text is included in our module; the Torch
reference is independently written from the mathematical architecture and
training-parameter specification, with attribution. It is not the original
Keras program or published weights, and numerical identity is not asserted.

This audit-only caching is distinct from the original adapter review's
statement that no author software/weights were imported into the application.
Do not treat third-party GPL/AGPL source or weights as Apache-licensed by
reference to this repository. No MultiMolecule implementation/checkpoint is
used; its model card was a secondary implementation cross-check only.

Protocol facts retained: read-depth-ranked top280000, top20000 test; three
same-padding k8 convolutions with120channels and a40-unit dense layer;
MSE/Adam .001/batch128; the runnable training example requests3epochs and
head dropout .2. This does not establish how the separately saved published
main model was trained. The example scaler helper fits on test labels;
our raw-MRL inverse transform instead uses the frozen train-only scaler.
The repository uses a processed PKL not bundled in the source snapshot;
exact CSV/PKL identity and historical tie order remain unverified.
