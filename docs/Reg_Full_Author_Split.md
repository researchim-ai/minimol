# Full public author train/validation/test comparison

20November2026. User explicitly supersedes the inner-subset training protocol:
train on the public author training split and evaluate both finished models on
the public author test split. No extra random/locus holdout from train.

## Data

Pinned existing raw source: data/raw/malinois, HuggingFaceBio dataset revision
e7310a37e760ebf85564e8f1a94c8bd0ef25e018, corresponding to corrected Gosai TableS2.
Use every eligible original train row. All three activity values and SEs must
be finite, with all SE<1, matching the public author inference notebook's common
quality filter. Train668946source rows →627661eligible. Validation62406source
rows →58811eligible, chromosomes19/21/X. Test chromosomes7/13, all eligible rows
read only by the final evaluation job. Both models use the identical test rows,
labels and assay order; sequences shorter than200bp are retained, never truncated.

This reconstructs the public split protocol, not the inaccessible historical
gs://syrgoth/data/MPRA_ALL_v3.txt row list. Historical global6SD trimming is not
reproduced; no test-label-derived trimming statistics are introduced into fitting.
The raw public projects include CRE/GTEX/UKBB; the historical checkpoint names
BODA/GTEX/UKBB. Earlier source audit matched corrected original-train values.
Document these differences instead of claiming bit-identical historical data.

Only train and validation arrays are cached before fitting. Test source is
checksummed without parsing a test dataframe. Chromosome/exact/RC overlap checks
are mandatory. Data and weights remain ignored LOCAL_USE artifacts.

## Model and optimization

Unchanged compact GatedReg915375parameters. Start seed11 with the encoder from
the completed train-only Basset feature transfer; location/scale heads are fresh
at the same seed. That representation used only original train-chromosome DNA,
not published Malinois MPRA predictions. All new supervised training uses every
eligible public train example. Existing feature preprocessing is not rerun.

Loss remains L1+5assayKL+Brier, AdamW3e-4/weightdecay0.01, batch128, canonical
orientation and cosine60epochs. Selection now uses full author-validation
macroMAE; patience12. Profile interrupts after two epochs of the SAME60epoch
schedule. After runtime admission, resume optimizer/RNG/loaders and finish to
early stopping or60epochs. No repeated two-epoch warmup and no inner calibration
holdout from training.

## Final comparison

Only after training completes and best checkpoint is fixed, evaluate both
Minimol and published Malinois on the entire eligible test7/13. Malinois uses
its published4.107Mweights, author600bp flanks for every actual insert length,
and full-construct RC averaging. Primary: macroMAE(rawlog2FC), per-assay
MAE/Pearson/Spearman. Secondary: Brier over0.25/0.75/1.25/1.75 thresholds,
calibration fitted on the same complete validation split for both models.
No test-dependent checkpoint or hyperparameter selection. Report paired
conservative-locus bootstrap descriptively. chr7/13 were inspected earlier in
the project, so this is a public-split replication comparison, not a newly
untouched independent release holdout.

## Execution and budget

Superseded subset continuation reg_gated_features_rung24_v1 stopped with its
saved epoch20checkpoint preserved. Waiting reg_gated_features_finish_v1 cancelled
before any fit. Original remaining allowance13853.068539−1241.439271=
12611.629268seconds. No reset. New artifacts: reg_full_author_v1.
Jobs: cache preparation180s; profile2epochs600s; admission30s; continuation10800s;
final full-test comparison600s. Admission projects remaining58epochs from real
profile with20% margin and reserves600s for final comparison. On NO_GO, preserve
profile and stop rather than silently changing budget or recipe.

Tests cover strict whole-row SE filtering, full eligible row inclusion, forbidden
test parsing during cache preparation, train-chromosome safety, bit-exact
profile/resume, fitting refusing test arrays, and published-model600bp/variable
length inference parity. Existing frozen inner trainers and benchmarks unchanged.
