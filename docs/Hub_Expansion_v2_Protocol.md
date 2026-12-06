# Data Hub v2: larger measured cohort and fixed CPU comparison

Continue the user-authorized data/model platform work. Preserve all v1 sources,
recipes, assemblies and model files. No new GPU job or model selection on test.

First fix the tiny binding example by metadata-only discovery for EGFR CHEMBL203,
ChEMBL37. Inspect at most20000 activity metadata rows with fixed predicates:
IC50/equality/nM/binding assay. Allowed response fields only activityID, assayID,
data-validity comment and duplicate flag; no measured values or SMILES in
selection. Require a full scan of this bounded population, clean-count>=300,
targetconfidence9, same direct target and no explicit variant sequence.
Select highest clean count, tie by assayID. Record rejected assay metadata.
Release changes, duplicate pages or unexpected fields fail the selection.

After selection, freeze one new source entry with the same LOCAL_USE terms and
explicit assay/target; snapshot its measurements separately with before/after
release checks. Do not pool assays, concentrations, relations, endpoints or
mutant targets. Generated scaffold80/10/10 split uses seed11, exact/parent
cleanup only on train, source/eval rows preserved. Test is not materialized for
this development stage. If post-QC validation has fewer20groups or too few
rows, report low power and do not silently select a replacement by model score.
This remains one known target, not novel-protein generalization.

In parallel exercise the binary branch on existing reviewed TDC AMES cache,
with its labels, group audit and native primary AUROC. Do not reset original
official test splits or declare an official leaderboard result.

One fixed model comparison per cohort: v1 Ridge/LogisticRegression and256-tree
ExtraTrees(minleaf2/maxfeatures1.0/seed11/n_jobs2). No HPO, additional seeds,
validation-based source selection or automatic neural training. ChEMBL targets
explicitly pIC50=9-log10(nM); raw nM remain unchanged in assembly. Report MAE,
RMSE/Spearman or AUROC/AUPRC/Brier, constant baseline, group-aware descriptive
paired loss intervals, serialized model bytes and training time. Tree node
counts are not compared with neural parameter counts.

Same verified assembly and val record ordering for both models. Predict with
the existing API only after checkpoint and feature-code hash checks; reject
new targets/assays. Score changes never modify dataset choice or thresholds.
All new data, predictions, discovery records and weights stay ignored. Catalog,
recipes, code and attribution are versioned in Git; no publication is performed.
