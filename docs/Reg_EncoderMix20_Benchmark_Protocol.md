# Fixed EncoderMix20 versus published Malinois

User-authorized comparison of the already frozen EncoderMix20 checkpoint
ce097f1c9be009fc109e1a296c1810236200503ef4f284a92995f384d6010cb3
against published Malinois checkpoint
3052b12e424843b88c43f1b4a55c57f73daf00dee1e57e2df94e9c0fe215df6b.
No training, candidate selection, checkpoint changes or test calibration.

Use original public author validation chr19/21/X and test chr7/13. Identical
finite-target/finite-SE<1 QC for all three assays, verified sequence identities,
exact sequence train/validation/test disjointness. The historical public test
has already been inspected; this is not a fresh independent release holdout.
This does not reconstruct unpublished historical training rows or original
paper global 6SD filtering. No cross-dataset generalization claim.

Fresh inference for both models: FP32, TF32 disabled for cuDNN and matmul,
batch128, GPU0 only. Full600bp construct and RC semantics retained per model.
Primary endpoint mean three-cell MAE; secondary RMSE, Pearson, Spearman,
per-cell metrics, weak/moderate/strong activity strata, cell-choice accuracy
and regret. Report all outcomes, including regressions. Event Brier/NLL/ECE,
AUROC/AUPRC use the same validation-only sigma/temperature procedure for both
models. Validation calibration metrics are in-sample and descriptive.
Paired locus bootstrap CI95 (2000, seed731) descriptive after adaptive work.
No claim of winning all tasks or all models from a single-assay benchmark.

Cap600 seconds from the existing allocation, no reset; preserve all artifacts.
Weights and biological data remain ignored local-use artifacts. No publication.
