# CSV lab: your data → models → predictions → experiment journal

`minimol-lab` supports regression and binary classification from a user-provided
CSV. Choose a target column and either a SMILES column or explicit numeric feature
columns. The lab checks the input, compares fixed CPU models, saves all results,
and makes the selected model available for prediction. No dataset-license approval
prompt is involved; dataset terms remain recorded in the existing data index.

Install from this checkout:

```bash
python -m pip install -e ".[chem]"
```

Without installation, replace `minimol-lab` with
`PYTHONPATH=src .venv/bin/python -m minimol.lab` from the repository root.
For existing dataset locations, use [DATASETS.md](../DATASETS.md).

## Train on molecular measurements

Suppose `measurements.csv` has a `smiles` input column and a numeric `logS` target,
with all measurements referring to the same endpoint and units:

```bash
minimol-lab inspect measurements.csv --target logS --task regression --smiles smiles --units logS
minimol-lab train measurements.csv --target logS --task regression --smiles smiles --units logS --out artifacts/lab/solubility-01
```

A binary task requires labels exactly 0 and 1:

```bash
minimol-lab train measurements.csv --target active --task binary --smiles smiles --metric average_precision --out artifacts/lab/activity-01
```

For user-defined experimental groups and existing partitions, add
`--group series_id --split partition`. The split column must contain exactly
`train` and `validation`. Identity, scaffold, and user-group overlaps are rejected;
they are not repaired by silently moving or dropping rows.

## Train on numeric features

Numeric inputs do not require RDKit. Feature names must be explicit, and target,
group and partition columns cannot be used as input features:

```bash
minimol-lab train measurements.csv --target response --task regression --features molecular_weight logp tpsa --group compound_series --out artifacts/lab/numeric-01
```

This supports user-prepared biological features too; it does not automatically
encode raw proteins, images, or RNA in this version. All features and targets must
be finite. Missing values and malformed rows cause an error rather than automatic
imputation. Binary labels that contradict each other for an identical input are
rejected; repeated regression measurements remain grouped and are retained.

## What gets trained

Every run compares the same fixed methods:

- A TRAIN-only median (regression) or positive-label prior (binary).
- Ridge regression or Logistic regression, with TRAIN-only feature normalization.
- ExtraTrees: 64 trees, maximum depth 16, minimum leaf size 2, square-root feature
  selection and two CPU workers.

There is no hyperparameter sweep. Default primary metrics are MAE for regression
and sklearn average precision for binary classification. Alternatives are RMSE,
AUROC or Brier, chosen with `--metric` for the appropriate task. All candidate
metrics are saved, including a constant winning when learned models do worse.
Ties select constant, then linear, then ExtraTrees.

Molecular encoding is a chiral Morgan radius-2 fingerprint with 1,024 bits plus
eight RDKit descriptors. It preserves the supplied molecular representation;
no automatic salt/tautomer standardization is claimed. Default splitting connects
chemical identities, Murcko scaffolds (identity fallback for acyclic molecules),
and optional user groups. Twenty percent of connected groups, rounded upward,
are assigned to validation by fixed label-independent hashing. Numeric rows use
exact feature identities and optional user groups. The split seed stays fixed at
11; `--seed` changes the estimator seed only.

Both partitions need at least two rows. Binary train and validation must each
contain both classes. If this is impossible under the selected groups, preparation
fails and asks for more suitable data or an explicit split; it does not repeatedly
try random partitions. Fewer than 20 validation groups are flagged as low power.

## Predict with the selected model

`new_molecules.csv` needs the input columns used during training; the target and
training file are not needed:

```bash
minimol-lab predict artifacts/lab/solubility-01 --csv new_molecules.csv --out artifacts/lab/predictions.json
```

The result preserves CSV row order and records the selected model, output units,
input checksum and predictions. Invalid SMILES fail explicitly in this CSV workflow.
There is no silent prior fallback here. Use a new output file.

Models are numeric NPZ arrays and JSON metadata, not pickle/joblib files. Exported
predictions are checked against the fitted sklearn model on validation before a
run completes. The tree interpreter reproduces sklearn's float32 input conversion.
The standalone `minimol.lab_runtime.predict(bundle, frame)` API does not import
sklearn or need the training CSV. Model metadata pins the runtime source checksum.

## Journal, comparisons and reproduction

```bash
minimol-lab runs --root artifacts/lab
minimol-lab compare artifacts/lab/solubility-01 artifacts/lab/solubility-02
minimol-lab reproduce artifacts/lab/solubility-01 --csv measurements.csv --out artifacts/lab/solubility-replay
```

Every run has its own new directory. Existing runs are never overwritten. The
journal scans saved run records instead of maintaining a mutable central database.
It distinguishes completed, failed, incomplete, and integrity-failed runs.

A completed run contains:

- `report.json`: dataset checksum/path, endpoint/units, exact recipe and dependency
  versions, all metrics, selected method, CPU duration and reproduction provenance.
- `split.json`: source row positions, group membership and train/validation roles.
- `validation_predictions.csv`: validation targets and all three candidate outputs.
- Three model directories with numeric weights and inference metadata.
- `manifest.json`: checksums of the complete run payload; `status.json`: run status.

Comparison checks source bytes, split assignments, input/target/task, endpoint,
units and primary metric. Incompatible runs are shown as noncomparable and the
command exits with code 1. This is a development comparison, not a significance
test or an independent leaderboard.

Reproduction requires the same source CSV bytes, training code and recorded
package versions. `--csv` allows relocating the exact input file. If omitted,
the original recorded path is used. Retain your original CSV; it is not copied
into the model package. Prediction does not require the source CSV.

## Scope and completed checks

Limits: UTF-8 CSV, up to 64 MiB / 50,000 rows, 1–256 numeric features or one SMILES
column; one target, endpoint and unit definition per run. Units default to
`as_provided` if not specified. There is no automatic conversion or validation of
physical assay semantics, censored-label handling, multiclass fitting, independent
test assessment, neural architecture search, or LLM/VLM training in this command.
Those remain separate task-specific workflows.

Local real-data integration exercised binary CYP3A4-substrate (535 train/validation
rows) and AqSolDB regression (7,985 rows), preserving their existing partitions.
All three methods were saved per task; test_reference.csv opens were blocked.
These are integration/development runs, not new release-model or superiority claims.
Evidence: `artifacts/csv_lab_v2/integration.json`. Tests also cover grouped leakage,
TRAIN-only normalization, numeric export, tampering, reproduction and failed runs.

Generated data, model arrays and run journals stay under ignored artifact directories.
This command does not publish datasets or weights.

Installed-package acceptance also passed for both inference tasks, the journal,
noncomparable-task detection, and a fresh exact-recipe binary reproduction while
original checkout/source-data reads were blocked. Both prediction replay errors
were 0.0. The previous clean CPU dependencies were reused, with the exact training
threadpoolctl 3.6.0 distribution copied into the isolated installation; the original
clean environment was preserved. The initial 3.8.0 mismatch correctly refused
reproduction. This is not a new network dependency-resolution test.

Receipt: `artifacts/csv_lab_v2/installed_v2/acceptance.json`.
The repeatable checker is `scripts/check_csv_lab_installed_v1.py`.
No external-user acceptance or independent biological confirmation is implied.
