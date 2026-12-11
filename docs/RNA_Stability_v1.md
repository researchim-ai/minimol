# Compact RNA stability models for human and mouse

7 December 2026. A newly trained shared model predicts the **species-specific
aggregate stability PCA score** from observed mRNA regions and splice annotations.
It has **24,762 parameters**, or **74,286** for the fixed three-seed ensemble serving
both species. This is a new task family alongside the existing MRL models.

The original [Saluki dataset](https://zenodo.org/records/6326409) and the
[human](https://huggingface.co/datasets/morrislab/rnahl-saluki-human) and
[mouse](https://huggingface.co/datasets/morrislab/rnahl-saluki-mouse) redistributions
declare CC-BY-4.0. [Recorded terms, attribution and hashes](../LICENSES/RNA_Saluki_2022_Source_v1.md).
Own newly trained tensors are Apache-2.0. Raw data retain CC-BY-4.0.

## The measured result

The predeclared primary comparison passed on **3,905 heldout rows / 2,350 joint
connected groups**. The comparator was selected on validation separately for
each species from median, Ridge, ExtraTrees and a matched separate neural
ensemble. Both selected comparators were the separate neural ensembles.

- Human: shared ensemble MAE **0.58219943** versus **0.59166090** for the separate
  ensemble, a **1.60%** point reduction. Spearman: **0.66982** versus **0.65430**.
- Mouse: shared ensemble MAE **0.60838246** versus **0.61407087**, a **0.93%**
  point reduction. Spearman: **0.64742** versus **0.63603**.
- Primary macro MAE, standardized by each species' TRAIN target standard deviation:
  **0.59626822** versus **0.60385069**, a **1.26%** reduction.
- Paired joint-group bootstrap, 2,000 draws: primary MAE-difference 95% interval
  **[−0.01116650, −0.00399928]**. The frozen gate required an interval below zero
  and at least 1% relative improvement. It passed, conditional on this split/fits.
- Secondary per-species intervals use 97.5% coverage for two comparisons:
  human **[−0.01488022, −0.00379506]**;
  mouse **[−0.01167288, +0.00006073]**. **The mouse gain is not separately confirmed.**

Both separate ensembles together store **148,572 parameters**, twice the shared
ensemble's count. This is a reduction in weights needed to serve both contexts,
not evidence of twice the inference speed. One shared single is not an ensemble.

All controls and seeds are retained. ExtraTrees MAE was 0.72500365 for human and
0.74646099 for mouse; its point gaps are larger, but it was not the selected
strongest primary comparator. No test-based best-seed replacement was made.
The native inference bundle is **347,212 bytes**, including all three shared seeds,
normalization, model card and notices.

## Inputs and endpoint

The distributed targets are the first PCA component of aggregated half-life
measurements, separately for human and mouse. The source cards describe 39 human
and 27 mouse transcriptome-wide datasets. **Predictions are not hours, individual
cell-specific half-lives, MRL, therapeutic efficacy or calibrated uncertainty.**
Per-experiment conditions and labels cannot be recovered from these scalar tables.

The model uses all observed UTR5/CDS/UTR3 regions without cropping, encoded as
16-bin trimer maps and scalar features. It adds 64 in-frame CDS codon frequencies
and 48 splice-position densities. A shared region encoder and annotation branch
feed a known-species FiLM condition and two output heads. The representation is
lossy; complete observed inputs do not imply exact preservation of nucleotide order.

Inference requires uppercase ACGT, an explicitly annotated complete coding span
and a binary splice track aligned to the concatenated transcript. Do not silently
substitute a zero track for missing annotation. The API accepts up to 512 records
per call and exactly the contexts `saluki_human_pc1` or `saluki_mouse_pc1`.

## Data and frozen experiment

Source paths are in [DATASETS.md](../DATASETS.md), accessible with
`minimol-data show rna.saluki2022.human` and `rna.saluki2022.mouse`.
Both raw files match their upstream LFS SHA256 values; no author code or weights
were downloaded or executed. The separately inspected translation-efficiency
dataset declares an unknown license and was not downloaded for training.

Input QC admits **12,905 of 12,939 human** and **13,697 of 13,723 mouse** records.
The 60 rejected records have incomplete/missing codon-start annotations; exclusions
were determined without decoding numerical targets. Valid binary splice tracks
and a full-transcript limit of 25,000 nt were also checked; neither rejected extra rows.

Joint exact nonempty same-role region identities and casefold gene symbols are
connected across both species, then assigned by fixed label-independent hashing:

- Human: **9,020 TRAIN / 1,996 VAL / 1,889 TEST**.
- Mouse: **9,574 TRAIN / 2,107 VAL / 2,016 TEST**.

Same-symbol grouping is a conservative proxy, not a full orthology/homology split.
These are our own partitions, not the original Saluki paper's train/test protocol.
This compares our fresh models and controls, **not original Saluki predictions or
literature SOTA**. Both species come from the same aggregated data collection;
this is not an independent laboratory replication or zero-shot species transfer.

Nine fresh CPU fits used three seeds each for shared, human-only and mouse-only
models of the same architecture. Each completed 30 epochs with batch512, AdamW
and a 120-second cap; total neural fit time was about **102.4 seconds** on CPU with
two threads. Shared training balances species in standardized-target MSE. All input
and target normalization is TRAIN-only and species-specific. VAL chooses the best
completed epoch. The shared ensemble's validation macro gain was 1.40%, passing
the frozen 1% development threshold before test access.

Training/test protocols:
`configs/research/rna_stability_v1.json` and
`configs/research/rna_stability_assessment_v1.json`.
Numerical modules, raw data, partitions, normalizers and fitted weights are pinned.
Cached Parquet FLOAT targets are uint32 symbols; only selected TRAIN/VAL symbols
were decoded during fitting. All test method predictions were persisted and hashed
before test floats were decoded. An independent Arrow decoder matched exactly.
**This test is now consumed; no subsequent HPO or calibration may use it as fresh evidence.**

## Use the local bundle

After installing a current checkout/runtime wheel:

```bash
minimol-rna-stability artifacts/rna_multitask_v1/package/bundle \
  --input artifacts/rna_multitask_v1/package/input0.json --out /tmp/stability.json
```

Use `input1.json` for the packaged mouse example. `--single` uses the predeclared
seed11 convenience model; it is not selected by test quality. The portable archive
is `artifacts/rna_multitask_v1/package/minimol-rna-stability25k-v1.tar.gz`.
Its inference payload contains only three weights, normalization, license, card,
notice and manifest. Source/target tables and reference-model weights are separate.

The command is also available as `python -m minimol.rna_stability_inference`.
Input shape:

```json
{"context":"saluki_human_pc1","records":[
  {"utr5":"AAA","cds":"ATGCCC","utr3":"TTT","splice":[0,0,0,0,0,0,0,0,0,0,0,0]}
]}
```

This artificial shape example only illustrates annotation alignment, not a validated
biological construct. The packaged examples use actual VAL input tracks.

Independent verification regenerates every development checkpoint prediction and
all test predictions, controls, selection decisions and group intervals exactly.
Raw annotated VAL single/ensemble API replay is exact for both contexts. A separate
installed CLI check uses the existing clean CPU dependency environment and blocks
opens into the original checkout/data. Reusing these dependencies is not a new
dependency-resolution or independent biological validation experiment.

Receipts live in `artifacts/rna_multitask_v1/` and
`artifacts/clean_runtime_v1/rna_stability_acceptance/`; numerical assets stay outside
Git. Registry v46 adds two logical single/ensemble entries pointing to the **same
three shared tensors**, not four separately trained species products. The older
nine-profile kit and release candidate are unchanged; this is a separate local asset.

Next: preserve this benchmark and package; obtain a genuinely new measured
study/assay for transfer, distinguish zero-shot from support/query adaptation,
and compare stronger published methods under matched source splits before any
broader claim. The earlier failed Sugimoto→PERSIST transfer remains negative.
