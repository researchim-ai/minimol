# Minimol Research Preview

Minimol is a research lab for molecular and biological ML. The preview includes
compact models, a dataset catalog, tools for fitting and reproducing baselines,
and an artifact-graded agent benchmark.

## Run the examples

Use Linux x86_64 and Python 3.12. Download
`minimol-research-preview-install.tar.gz` and `SHA256SUMS` from the release
assets. Compare the archive's SHA256 with its line in `SHA256SUMS`, then run:

```bash
tar -xzf minimol-research-preview-install.tar.gz
python3.12 install/install_own_release_v1.py install --out minimol-preview
```

The installer verifies the bundle, creates a new CPU environment, and checks
25 inference profiles. It needs network access to install dependencies. Use a
new output directory and see `minimol-preview/report.json` for the results.
The source archive documents training and data access in
`docs/Research_Environment_Plan.md`. Its `docs/Own_Clean_Installation_v1.md`
describes the verified dependency lock and offline workflow.

```bash
minimol-preview/env/bin/minimol-lab series list \
  --root minimol-preview/series/minimol-own-extended-v2
minimol-preview/env/bin/minimol-lab megascale inspect \
  --package minimol-preview/megascale/minimol-megascale-residual-42k-evaluated-v1
```

The release also provides the source archive and each model archive separately.
Standalone model archives require a compatible runtime. Source and own weights
carry Apache-2.0. Dataset attribution and terms travel with the respective model
packages and are indexed in `DATASETS.md` in the source archive.

## Models in this preview

- **RNA translation.** Predicts reported MRL from observed regions in the
  Sugimoto assay. Ensemble MAE 0.6723 versus 0.7583 for ExtraTrees on the
  within-study test. The PERSIST transfer experiment failed.
- **RNA stability.** Predicts species-specific aggregate PC1 for human and
  mouse inputs with splice annotations. Shared ensemble MAE 0.5822 for human
  and 0.6084 for mouse. The mouse secondary comparison is inconclusive.
- **CYP.** Six substrate/inhibitor endpoints across CYP2C9, CYP2D6 and CYP3A4.
  The ensemble improved the primary point metric in four of six comparisons
  with ExtraTrees. The CYP3A4 substrate AUROC was 0.6655 versus 0.6252.
- **Solubility.** Predicts aqueous logS under the AqSolDB task contract.
  Single and ensemble profiles use the corresponding published source split
  evidence in the bundle.
- **GB1 fitness.** Scores variants at four positions in the Wu 2016 assay.
  Applicability is limited to that assay.
- **MegaScale stability.** Two profiles for short protein domains of 37–72
  amino acids with one or two substitutions. Component MAE is 0.6463 for
  the 42k model and 0.6540 for Ridge. Spearman is 0.6169 and 0.6227,
  respectively. The MAE difference interval includes zero.
- **BBB/logBB.** Optional experimental profile. Its measured gain is unconfirmed.

The 25 configurations include single and ensemble variants. Per-assay metrics,
source terms and model cards are available in the bundles and the source guide.
The local agent benchmark passed 14 of 14 tasks, including CYP fitting and
reproduction. Its participant had access to the project checkout.
