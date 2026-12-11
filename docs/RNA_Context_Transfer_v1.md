# Sugimoto → PERSIST: frozen research transfer

7 December 2026. **The 20k full-context model did not transfer successfully to
PERSIST without adaptation.** This does not change its within-Sugimoto result:
fixed ensemble MAE 0.67234 versus 0.75826 for ExtraTrees, 11.33% lower on the original
gene/exact-region holdout. [Original protocol and result](Full_Context_RNA_v1.md).

## What was actually measured

The source model and all controls were fitted only on Sugimoto TRAIN. Three
original checkpoints, original TRAIN normalization, all three non-neural controls,
and the fixed ensemble were frozen. There were **zero new fits** and no target
calibration, seed selection or target-based subsets.

The target is the 203-record CC-BY-4.0 mRNABench redistribution of
[Leppek et al. 2022/PERSIST-seq](https://doi.org/10.1038/s41467-022-28776-w),
revision 144d6d835fc59a6953a9c8f31b1ffc16a47dd04d. The paper describes synthetic
mRNA translation measurements in HEK293T; this differs from the original
Sugimoto isoform context. Per-record chemistry and equivalent endpoint scaling
are not resolved by the redistributed card. No interchangeable assay units are
assumed. [Paths, SHA256 and attribution](RNA_External_Data_v1.md).

Before target decoding, the input audit found:

- All 203 records have admissible annotated UTR5/CDS/UTR3 inputs.
- Zero exact full-transcript overlaps with all 9,278 prepared Sugimoto records.
- Zero same-role exact nonempty-region overlaps with Sugimoto TRAIN.
- Only **two connected exact-region groups**, with 202 records in one group.
  This is a conservative grouping rule, not a claim that every connected pair
  is the same biological sample.
- All 18 numeric input descriptors lie within source TRAIN marginal min/max.
  Passing this simple range check did **not** establish transfer reliability.

The protocol therefore predeclared descriptive Spearman ranking as primary,
with raw source-unit MAE/RMSE as calibration diagnostics only. With fewer than
20 independent connected groups, there are no row-bootstrap intervals, p-values,
formal superiority claims or independent-confirmation claims. Public dataset
viewer examples had previously been seen; this is not a strictly blind source.

## Results, including failures

- Fixed ensemble: **Spearman −0.14111**, raw MAE 3.38138, RMSE 3.40764.
- Original VAL-selected ExtraTrees: **Spearman +0.10357**, raw MAE 2.97454.
- Ridge: Spearman +0.03165, raw MAE 5.05774.
- TRAIN-median constant: Spearman undefined, raw MAE 2.92825.
- Seeds 11/29/47: Spearman −0.11818/−0.10592/−0.11862;
  raw MAE 3.23951/3.56424/3.34040. None replaces the fixed ensemble.

Mean target is 1.52014, versus mean ensemble prediction 4.90151. The scale shift
explains why raw absolute errors must be interpreted cautiously; it does not
explain away the negative ranking result. The study/assay/input differences are
plausible failure sources, not causally isolated findings from this experiment.

This target cohort is now **consumed development evidence**. It must not be used
for new hyperparameter search, calibration and then advertised as fresh transfer
confirmation. The public `minimol-mrna` API still requires its original Sugimoto
context. The research wrapper records both contexts and uses the frozen encoder
and weights directly; it does not relabel PERSIST requests as Sugimoto.

## Reproduce the completed diagnostic

Frozen specification: `configs/research/mrna_transfer_v1.json`.
It pins 38 source, code, input-data, control and checkpoint dependencies.
Actual receipts are in `artifacts/mrna_transfer_v1/` and are intentionally ignored
by Git. Raw source locations and terms are in the data catalog.

```bash
PYTHONPATH=src python -m minimol.research_mrna_transfer predict \
  --config configs/research/mrna_transfer_v1.json --out /tmp/transfer-predictions
PYTHONPATH=src python -m minimol.research_mrna_transfer assess \
  --config configs/research/mrna_transfer_v1.json \
  --predictions /tmp/transfer-predictions --out /tmp/transfer-assessment
PYTHONPATH=src python scripts/check_mrna_transfer_v1.py \
  --predictions /tmp/transfer-predictions --assessment /tmp/transfer-assessment \
  --out /tmp/transfer-verification
```

Use fresh output paths. Prediction reads projected input columns only and saves
all seven prediction vectors before the separate assessment command can decode
targets. Sealed FLOAT decoding matches Arrow exactly. Independent replay regenerated
all seven vectors with maximum absolute error 0.0, then exactly recomputed cached
metrics with fresh target decoding and training-label loading blocked.
Local artifact pins require the recorded original model/data files; this is a
research reproduction route, not a self-contained inference download.

## Next executable research stage

1. Preserve the current weights and both consumed assessments. Keep the existing
   within-study package available with its actual context and limits.
2. Acquire another measured RNA source with explicit paths, recorded source terms,
   study/cell/chemistry/assay metadata, endpoint transform and annotation provenance.
   Different endpoints such as half-life and ribosome load must not become one
   regression target. An extra redistribution of the same study is not replication.
3. Before outcome decoding, audit full transcripts, same-role regions, constructs,
   available replicate IDs and study ancestry. Reserve a genuinely new study or
   independently grouped cohort; require at least 20 groups for the planned group
   uncertainty analysis, otherwise report descriptive results only.
4. On newly admitted TRAIN/development data compare the existing small encoder
   with one context-conditioned shared-encoder candidate and endpoint-specific
   heads. Compare matched median/Ridge/ExtraTrees using the same allowed metadata.
   Freeze at most one bounded recipe comparison initially; no large architecture
   sweep justified by the present negative result.
5. Separate two claims: zero-shot transfer uses no target-study labels; few-shot
   adaptation fits its head/calibration only on an explicit target support set and
   is evaluated on disconnected query groups. An unseen study-ID head cannot make
   a valid zero-shot prediction without a defined fallback.
6. Freeze candidate, comparator, units, primary metric, split and prediction receipt
   before the new assessment. For commensurate MRL use paired group MAE; across
   unresolved assay scales retain ranking diagnostics without a calibrated-MAE
   superiority claim. Require measured gain before expanding the release scope.

New data admission and a trainable multi-study model are **not completed by this
diagnostic**. Current execution queue: `configs/research/bio_next_stage_v38.json`.
