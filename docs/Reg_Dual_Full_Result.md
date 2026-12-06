# Full-data distillation and retained fixed mixture

29 November 2026. User accepts the mixture and requests stronger results plus a post draft. A full-data student run and a fixed public-test comparison are complete; no publication performed.

## Outcome

- Preserve EncoderMix20 compact anchor (2,053,540 parameters); the full-data candidate fails unchanged validation gates.
- Retain the own-plus-Malinois mixture (7,810,916 parameters, five views) as a separate runnable research model.
- On the same 62,582 reused public test sequences, mixture MAE **0.3290762983** vs Malinois **0.3454387254**, reduction **4.736709%**.
- Macro RMSE **0.5003924821** vs **0.5187283707**, reduction **3.534777%**.
- Mixture includes the published Malinois checkpoint itself, has1.902× its parameters and5 vs 2 views. No equal-size/independently-trained/universal/SOTA claim.

## Public-test details

- K562: MAE 0.337242764 vs 0.353832878; RMSE 0.521247400 vs 0.541772223.
- HepG2: MAE 0.307266533 vs 0.322733044; RMSE 0.456702748 vs 0.473731155.
- SK-N-SH: MAE 0.342719597 vs 0.359750254; RMSE 0.523227299 vs 0.540681734.
- weak: n=32672; MAE 0.228292141 vs 0.244847797.
- moderate: n=22069; MAE 0.328614748 vs 0.341197006.
- strong: n=7841; MAE 0.750324348 vs 0.776521154.

Macro Pearson 0.892388880 vs 0.883897770; Spearman 0.839145221 vs 0.824866686. All 12 cellwise MAE/RMSE/Pearson/Spearman comparisons favor mixture. Best-cell choice accuracy 0.650139018 vs 0.640519638; regret 0.100088931 vs 0.104383993.

Paired locus bootstrap candidate-minus-Malinois MAE CI95: **[-0.017962274204752014, -0.014788528254207348]**, 2000replicates/20,944loci. Descriptive after prior adaptive public-test use, not corrected for selection history or independent release evidence.

Calibration uses identical validation-only residual-sigma and scalar-temperature fitting, frozen before test. These are externally calibrated point models, not native probability heads.
- brier: 0.070142560 vs 0.073890615.
- nll: 0.237348726 vs 0.248435148.
- ece_10_equal_width_bins: 0.016471896 vs 0.018868777.

All 12 event AUROCs and all 12 AUPRCs also improve. The aggregate strict-wins flag covers the predeclared regression/choice/stratum and three calibration metrics; it does **not** mean every reported statistic improves. In particular absolute cellwise bias is worse for all 3 cells. Bias remains a development target; do not fit offsets or mix weights on this test.

Original public test chromosomes7/13; common finite-three-assay/finite-SE<1 QC. Raw source hashes and existing ordered test sequence/target identities verified, exact sequence overlap with train/validation rejected. Historical private preprocessing is not fully reconstructed. Both models inferred afresh in FP32, cuDNN/matmulTF32 disabled, batch128 on GPU0. No training or alpha selection on test. Fresh baseline agrees with its pinned prediction cache.

## Full-data student: negative result

Source MAE 0.3771747651, RMSE 0.5761711708. Final student MAE **0.3784980257**, RMSE **0.5768780316** on the same 58,811 validation sequences.
Teacher reconstruction MSE on validation: 0.0276355073. Correlations, moderate activity and cell choice improve, but weak/strong errors and aggregate MAE/RMSE regress. Source-relative paired MAE CI95: [0.0004642632115514971, 0.0021583303204913687] (descriptive).

Actual full coverage:2 epochs × 627,661 =1,255,322 presentations, 2454 updates at batch 512 with full/variable-length grouping; no rows dropped. All 2,053,540 student parameters trainable, including both convolution stems. Eval-mode RC averaging and dropout-off remain consistent with deployment. BF16training/FP32evaluation, seed11, LR1e-5warmup50 / cosine, AdamW WD0/clip 1, fixed final epoch2. No EMA, train-probe checkpoint search or true experimental labels in gradients.

Full target materialization uses teacher batch1024, stores only627,661 × 3 FP32 predictions (7,532,060 bytes including NPY header), no DNA/features copied. Exact ReplayStream resume checkpoints every 100 updates. Both stem gradients are finite/nonzero; actual stem weights change. All inference buffers unchanged, parameter cap satisfied, exported-model reload maxdelta 7.15255737e-07.

Gates unchanged: source MAE gain>=0.25%, source RMSE gain>=0.5%, each cell/weak/moderate/strong MAE regression<=0.5%. Full-horizon gate passes, all three quality gates fail. No source/primary alias replacement and no test inference of the failed student. Full training is therefore not a confirmed fix for this distillation recipe. Two epochs at one fixed recipe also do not prove a fundamental architecture limit.

## Verification and cost

Full stage 962.984836s (cap 1800); test stage 36.914745s (cap 180). Total **999.899581s**, remaining original allocation **56648.819314s**. No reset/new allocation. GPU0 only. Parent/stage/nested output hashes verified,26 CPU tests/Ruff pass, standalone mixture CLI smoke: 3 mixed-length DNA inputs passes. Source checkpoint ce097f1c9be009fc109e1a296c1810236200503ef4f284a92995f384d6010cb3 unchanged. No active jobs or automatic follow-on.

## Retained model and reproducibility

- configs/models/reg_dual_benchmarked_v1.json: same immutable component weights/blend, current evidence hashes and test metadata. Original reg_dual_research_v1.json remains unchanged.
- docs/Reg_Dual_Runtime.md and scripts/predict_reg_dual.py provide JSONL inference; rawlog2FC output, not native probabilities.
- scripts/run_reg_dual_full_v1.py / configs/evaluation/reg_dual_full_v1.json / docs/Reg_Dual_Full_Protocol.md.
- scripts/benchmark_reg_dual_public_v1.py / matchingconfig/protocol. Failed student excluded by the eligibility rule declared before validation/test.
- artifacts/reg_dual_full_v1/report.json; artifacts/reg_dual_public_benchmark_v1/report.json; artifacts/reg_dual_research_delivery_v1/verified_summary.json.
- scripts/render_reg_research_post.py regenerates the PNG/SVG and source JSON from verified test prediction files, including the preserved compact anchor. No test-based model choice.

## Post and next development priorities

Post draft: docs/posts/2026-11-29-minimol-research-update.ru.md. Shareable PNG/SVG plus numerical provenance in docs/posts/assets. All numbers checked against reports; experimental result, not a licensed weight release or universal biological validation.

Keep high-quality mixture and compact research anchor as separate products. Before more training, investigate why reconstruction improvement fails to translate into true MAE/RMSE; distinguish objective mismatch, teacher training exposure, parameterization/normalization and finite optimization horizon instead of assuming one cause. A targeted next recipe should align biological endpoints and use independently defined development checks; do not continue this MSE-only run blindly or tune bias/mix weights on test. Independent compatible assay evaluation and measured latency/throughput are priorities before release-level superiority claims.

Weights/raw tables/prediction caches remain ignored LOCAL_USE artifacts. No external data or code imported, no upload, Git commit, deployment or post publication performed.
