# BigSolDB adapter and measured-context workflow

The task is **log10(solute mole fraction)** from solute structure,solvent structure
and temperature under reviewed equilibrium/stable-phase declarations. It is
distinct from existing AqSolDB Solv. Source review:
[BigSolDB2.2](../LICENSES/BigSolDB22_Source_Review_v1.md).

Three pinned source files25.27MB were acquired and checked against publisher
size/MD5,then SHA256. Derived gamma labels were not acquired. The adapter joins
publication protocols and solid-form metadata without multiplying measurements.
Ambiguous or missing joins are excluded explicitly rather than guessed.

Accepted contract:`artifacts/bigsol_context_v2/data`,config
`configs/research/bigsol_data_v2.json`. Original125752rows become **72560**:

- TRAIN57086rows/613solutes/321chemical families.
- Validation9009rows/103solutes/76families.
- Holdout6465rows/76solutes/56families.

Excluded:319invalid structures,1538outside equilibrium scope,51335without the
required stable-phase verification. Conditions:200..500K,at most256atoms,
0<x≤1,no imputation or salt stripping. All raw metadata remains available;
prepared inputs preserve source IDs,method,form/phase,temperature and solvent.
They do not automatically expose every original protocol field as ML features.

Role assignment uses structures before outcome QC. Same scaffold/connectivity
and temperature curves stay together. Two repeated conditions with different
values are retained,not averaged;zero exact repeated measurements. There are
two shared publications between TRAIN/holdout,so no study-independence claim.

The initial preparation was rejected before fitting because an outcome-derived
duplicate flag appeared in inputs. Its source snapshot/QA rejection is retained
in `artifacts/bigsol_context_v1`;v2 excludes that flag and the loader rejects
the old schema. Tests enforce input/target separation and closed holdout loading.

## First bounded control

One fixed1027-coefficient Ridge(alpha10,lsqr) uses only solute/solvent Morgan512
features and temperature/reciprocal-temperature terms. Target scaling uses TRAIN.
Publication IDs,form labels,QC flags and labels are not predictors. Polymorph
identity is not encoded;this baseline is not a form-specific solubility predictor.

Validation MAE **1.59012**,RMSE2.01841,Spearman0.26067 in log-mole-fraction units.
TRAIN-median reference MAE **0.93942**:the current Ridge is worse. This is a
negative technical baseline,not a released neural Solv-Context expert. No HPO
or holdout scoring was done. Its inference exports numeric coefficients only.

Structure-only AqSolDB overlap across accepted solutes:TRAIN204/613exact,
VAL21/103,holdout27/76;connectivity233/28/32 respectively. Aqueous near298.15K
rows249/41/35. These are not new independent AqSolDB test labels:targets and
conditions differ,source-study independence is not established.

## Agent and installed CLI

Typed tools:bigsol.source.fetch/verify,bigsol.data.prepare,bigsol.overlap.audit,
bigsol.baseline.train. Fetch writes immutable raw cache and separate agent receipt;
the same verified cache can be reused without network/overwriting it.

Installed `minimol-context` accepts an explicit workspace. Supported stages:
source-fetch,source-verify,prepare,train,predict. Example from a research workspace:

```bash
minimol-context source-verify data/raw/bigsolv22_v1 --workspace "$PWD"
minimol-context prepare configs/research/bigsol_data_v2.json --workspace "$PWD" --out "$PWD/artifacts/NEW_DATA"
```

Before training,write a new pinned run config with the actual prepared report
SHA and data path;`bigsol_baseline_v1.json` is the recorded historical run,not
a wildcard identity bypass. Installed training materializes code-verification
snapshots from the installed wheel and refuses to overwrite different source.

Next:predeclare a context-model/strong-reference screen on TRAIN/VAL,freeze
choices before scoring the6465holdout. Keep source/chemical scope explicit;
do not tune the existing AqSolDB model using these incompatible units.
