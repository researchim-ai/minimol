<div align="center">

# Minimol

**English** · [Русский](README.ru.md)

**Compact models. Traceable data. Reproducible research.**

A research environment for molecules and biology — built for researchers and coding agents.

[Data](DATASETS.md) · [Get started](#get-started) · [Models](#models-and-tasks) · [Results](#what-the-results-show) · [Documentation](#documentation)

**Research preview · Local model packages · Apache-2.0 code**

</div>

---

Minimol brings together datasets with explicit paths and recorded terms, compact task-specific models, training recipes,
and tools for running auditable experiments. Use it to predict molecular properties, study
biological sequences, train a new model, or give an external agent a reproducible research workflow.

The project includes trained ML models, LoRA experiments, and image/text research pilots.
Capabilities and evidence are task-specific: this is an active research repository, with
working local packages rather than a published universal biology model.

The [research-agent challenge benchmark](docs/Agent_Challenge_Benchmark_v1.md) adds **14 artifact-graded tasks**: native RNA inference, data discovery, input contracts, evidence diagnosis, and real CSV training/reproduction. A deterministic smoke verifies the harness; independent external-agent comparisons remain open. This source addition follows the frozen local release v2.

The [full-chromosome gene check](docs/Carbon_Gene_Pipeline_and_Compact_Model_Plan_v1.md) now measures complete gene/exon recovery: Carbon-A gene F1=0.918 on yeast chromosome I; our old bacterial head with the author decoder has zero exact gene matches. A full structured eukaryotic gene predictor remains pending; compact binary-CDS candidates are trained.

[Local agent workflow check](docs/Agent_Local_Clean_Run_v1.md): **14/14 tasks** passed in the clean CPU environment, including real CYP fitting and exact reproduction. This current-chat run was unblinded and had checkout access; it is **not an independent external-agent comparison**. Commands and artifacts are retained.

[Clean CPU installation](docs/Own_Clean_Installation_v1.md) now passes for the23-profile series plus both MegaScale profiles. All35 dependencies were installed into isolated venvs; a second fresh installation from SHA-locked wheels passed offline with network blocked. All25 profiles pass, and the23 series golden outputs match exactly. Linux/Python3.12 tested; local assets only.

**MegaScale42k TEST completed:** on14references/8components, component MAE **0.6463 vs0.6540 Ridge**, Spearman **0.6169 vs0.6227**. The predeclared observed gate passes; the Ridge MAE interval includes zero and rank is slightly lower. Local evaluated42k and602parameter baseline profiles are available. This TEST is now consumed. [Results, tradeoffs and inference](docs/MegaScale_Holdout_v1.md).

Both evaluated profiles now run through `minimol-lab megascale` / `minimol-megascale`. Installed-wheel replay of all22,281inputs passed with checkout data/source access blocked. The later clean35-dependency/offline installation also passed; see the clean-install guide. [Runtime guide](docs/MegaScale_Installed_Runtime_v1.md).

**Portable stability tool:** `minimol-stability` / `minimol-lab stability` now inspect, verify, predict and rank variants. The relocated model archive and installed wheel exactly replay all23,067 frozen predictions with checkout/data/network access blocked. Existing dependencies reused; no new training or test selection. [Commands and contract](docs/Stability_Portable_Runtime_v1.md).

**Stability96k — first reserved TEST:** MAE **0.821 vs0.832** and Spearman **0.614 vs0.600** for Ridge, after5/5 TRAIN-CV MAE wins. ExtraTrees has lower MAE **0.807**; the paired Ridge MAE interval includes zero. A local evaluated package is available; this12-protein TEST is now consumed. [Results, scope and inference](docs/Protein_Stability_Holdout_v1.md).


**Protein-level development:** a TRAIN-only two-protein study found spurious float32 variance in constant features and added stable statistics/bounded feature projections. Neural mean transfer-development Spearman improved from **−0.120 to0.289**, but ExtraTrees remains **0.423**. No external rerun or release promotion. [Study](docs/Fluoro_Protein_Validation_v1.md).

**Fluoro85k external check:** frozen evaluation on51,713GFP variants from Sarkisyan2016 gives Spearman **0.405**, versus ExtraTrees **0.563** and mutation count **0.546**. One exact prior-cohort duplicate was excluded before labels. No confirmed external transfer advantage; this model remains a separate prototype. [Assessment](docs/Fluoro_External_Assessment_v1.md).

**New own-model training:** Fluoro85k predicts relative GFP-variant brightness ranks. Trained on two proteins, it reaches inner-validation Spearman **0.867** vs ExtraTrees **0.718**, but on a third whole protein gets **0.337** vs **0.340**. This85k-parameter prototype has no confirmed transfer advantage and stays separate from the default series. [Experiment](docs/Fluoro_Transfer_Pilot_v1.md).

**Extended own series:** six task families and23profiles, adding aqueous solubility, assay-specific GB1 fitness and an explicitly unconfirmed optional BBB/logBB screen. New `minimol-lab series panel` and `rank-variants` workflows preserve native units, contexts and invalid-input flags. All profiles passed source/installed CPU replay; this integrates existing weights, with no new quality claim. [Guide](docs/Own_Series_Extended_v2.md).

**Own RNA/CYP package:** three families, nine tasks and18single/ensemble profiles through `minimol-lab series`. Local weights/archive and an installed-wheel inference check are ready, without Carbon. These package existing trained models; public upload remains pending; clean dependency installation is now verified in the later unified own-series set. [Guide](docs/Own_Series_Runtime_v1.md).

**Own-series priority:** compact models for RNA translation/stability, CYP/molecular properties, protein fitness and regulatory activity. Carbon-A remains an optional DNA-annotation lab tool. [Series plan](docs/Own_Model_Series_v1.md).

**Lab Alpha starter:** `minimol-lab alpha doctor all` checks assets for three reproducible studies. `alpha create/run/resume/verify` covers fresh molecular fitting/export reproduction, fixed RNA training/prediction replay, and original-FASTA/GFF Carbon-A annotation evaluation. All13local jobs passed; this is scripted acceptance, not independent-agent evaluation. [Guide](docs/Lab_Alpha_v1.md).

**Carbon-A is available as a lab tool:** `minimol-lab carbon scenarios` lists seven executable DNA research tasks: CDS tracks, reference benchmarking, RC/context controls, substitutions, TRAIN pseudo-labels and hard-example mining. Includes GFF target preparation, local snapshot verification and run integrity checks. Full gene decoding uses the separate upstream pipeline. See the [Carbon-A Lab guide](docs/Carbon_A_Lab_v1.md) and [task catalog](configs/lab/carbon_a_tasks_v1.json).

Own compact fungal CDS models are trained: **3.86M parameters**, 5120 TRAIN windows across13 taxonomic groups and two development genera. The latest [data/capacity study](docs/Gene_Basidio_Data_and_Capacity_v7.md) improved native16kb F1 from **0.719/0.388 to0.751/0.447** (Coccidioides/Mycena) at the same model size and300-update budget. Secondary32kb RC averaging reaches **0.766/0.455**. A5.96M FFN variant barely improves mean Brier and lowers mean F1. Native Carbon-A reaches **0.990/0.981** with unequal pretraining exposure and98kb context: **Carbon-A is not beaten**. These remain research checkpoints; full-gene decoding and independent assessment are pending.

The diagnostic audit confirms the model can fit nine fixed TRAIN crops to F1 **0.991**, without implying generalization. It identifies false positives, uneven clade coverage, and a calibration/selection trade-off. The [Mycena reference audit](docs/Mycena_Development_and_Multicohort_v5.md) independently matches all32packed windows and CDS labels to RefSeq FASTA/GFF. Local coding-phase development targets are exported; best and last weights are retained. Earlier [warmup](docs/Gene_Warmup_v1.md), [multi-genus](docs/Gene_Multigenus_v2.md), [architecture](docs/Gene_Context_v3.md), and [expanded-TRAIN](docs/Gene_Expansion_v4.md) reports remain available.

## What you can do

- **Open and prepare data.** Use explicit local paths and pinned download links, with
  licenses and attribution already recorded; build task-specific datasets with identity and split checks.
  [Dataset locations](DATASETS.md).
- **Run compact models.** Predict with molecular, protein, RNA, and DNA specialists
  using explicit input schemas and saved preprocessing.
- **Train and compare.** Run supervised models and matched controls, inspect validation
  and test results, and preserve checkpoints, predictions, and negative findings.
- **Adapt language models.** Use completion-only LoRA training, native reload, generation,
  and numeric scoring against measured-task contracts.
- **Work through an agent.** Discover typed operations, plan a run, execute it, and inspect
  saved artifacts. Research sessions support dependencies, budgets, and resume/cancel.

The catalog contains **58 source/task entries**; this is not a count of downloaded or
training-cleared datasets. The research interface exposes **304 typed operations**;
tool availability is not evidence that an agent has solved the corresponding scientific task.

## Models and tasks

### Portable research packages

The [unified research kit](docs/Research_Kit_v2.md) provides **nine inference profiles
across four tasks**, sharing seven payload directories:

- **Solubility:** single-model and fixed-ensemble aqueous-solubility prediction.
- **BBB:** a single profile with endpoint-specific probability and logBB outputs.
- **GB1 fitness:** single and ensemble prediction for the measured Wu 2016 four-site assay.
  The compact rank-recipe model has **19,073 parameters**.
- **RNA translation:** single and ensemble MRL prediction for the supported
  HEK293T/eGFP/unmodified-U context and random-end 25/50-nt inputs.
  **37,153 parameters per model**; FP32 and optional FP16-storage profiles.

The RNA storage profiles share the same trained model family; they are not additional
architecture discoveries. Computation remains FP32 on CPU.

A separate [CYP package](docs/CYP_Canonical_Models_v1.md) covers **six binary endpoints**:
substrate and inhibition assays for CYP2C9, CYP2D6, and CYP3A4. Each model has
**207,217 parameters**. Eighteen trained seed models support fixed seed11 inference
or a three-seed mean per endpoint. Substrate and inhibition labels remain separate.

Packages currently live in ignored local artifact directories. They are **not included
in a Git clone**, and there is no public weight-download URL in this preview.

### Additional research tracks

A separate [full-context RNA package](docs/Full_Context_RNA_v1.md) now provides a **20,633-parameter** region CNN and fixed three-seed mean for the observed Sugimoto UTR/CDS/3UTR task. The local bundle is about **277 KB** including all three seeds. It is separate from the nine-profile kit and the old synthetic eGFPmodel.

A new [RNA stability package](docs/RNA_Stability_v1.md) serves human and mouse aggregate stability PC1 with **24,762 shared parameters** per model. The fixed three-seed ensemble uses half the total weights of two separate ensembles and passed the primary grouped holdout comparison. It requires real splice annotations; predictions are not half-life in hours.

[New external RNA data](docs/RNA_External_Data_v1.md): PERSIST-seq and Sugimoto, 11,896 full-mRNA records with pinned files and recorded CC-BY-4.0 terms. These enable a new full-context task; input auditing found no compatible confirmation cohort for the frozen 25/50-nt eGFP model.

- **Regulatory DNA and CDS:** MPRA activity, measured edit effects, lentiMPRA,
  and coding-region pilots. [Reg inference](docs/Reg_Tiny_Inference.md) ·
  [Protein/CDS models](docs/Protein_and_CDS_Models_v1.md).
- **Molecular properties and ranking:** lipophilicity, Tox21, censored Davis binding,
  and measured solvent/temperature contexts. [Regression models](docs/Compact_Regression_Series_v1.md) ·
  [Binding](docs/Bind_and_Precision_Davis_v1.md) · [Solvent-context data](docs/BigSol_Context_Workflow_v1.md).
- **Retrosynthesis:** a trained route ranker and bounded full-route search pilot,
  with retained negative comparisons. [Details](docs/RetroRank_Trained_Pilot_v1.md).
- **LLM adaptation:** a local LoRA backend and an Ames classification pilot.
  Binary-likelihood scoring works; reliable free-form JSON generation remains unresolved.
  [Backend](docs/Research_SFT_Backend_v1.md) · [Measured-task pilot](docs/AssayRank_and_LoRA_Pilot_v1.md).
- **Image/text:** trained BloodMNIST closed-vocabulary retrieval/classification pilots.
  A general generative VLM is not implemented. [Details](docs/Cell_VLM_and_Retro_Verifier_v1.md).

These tracks have different readiness and source restrictions. An architecture, registry
entry, or local checkpoint does not automatically qualify as a released model.

## Get started

### Unified local release

The [unified candidate](docs/Unified_Release_v2.md) combines the existing kit and CYP
packages with the new MRL/stability models. It includes checked examples and a
single first-run command for **27 inference configurations**:

```bash
minimol-release-demo /path/to/minimol-local --out /path/to/first-run
```

[Verify, unpack and install](docs/Unified_Release_Install_v2.md). Code, weights and
data remain separate assets; the candidate is local and has not been published.

### Install from this checkout

Package metadata requires Python 3.10+; the clean CPU installation was verified on
**Linux x86_64 with Python 3.12**. RDKit is required for molecular workflows.
Install the PyTorch build appropriate for your machine if you need a specific CPU/CUDA setup.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[chem,dev]"
```

Optional extras include `hf`, `decision-lora`, `serve`, `export`, and `boost`.
For exact versions and the isolated CPU reproduction procedure, use the
[clean installation guide](docs/Clean_CPU_Installation_v1.md).

### Explore without downloading datasets or weights

Run from the repository root:

```bash
minimol-data list --available
minimol-hub list
minimol-hub models
minimol-research tools
```

These commands inspect local metadata and dataset locations. Download links, local paths,
and recorded terms are in [DATASETS.md](DATASETS.md). Training and inference use the
corresponding prepared inputs or model packages.

### Check your installation and run the original kit/CYP demo

```bash
minimol-demo doctor
minimol-demo run --kit /path/to/kit --cyp /path/to/cyp-bundle --out artifacts/first-run
```

Supply either bundle or both. With both, the demo runs nine kit profiles and twelve
CYP single/ensemble modes on illustrative inputs, saving predictions and a checksummed
report. It runs on CPU and requires a new output directory. `doctor` checks package
metadata; the demo checks actual inference. [First-run guide](docs/First_Run_v1.md).

### Predict with a local research kit

With an unpacked kit, including its example inputs:

```bash
minimol-predict-v2 /path/to/kit \
  --profile solv-single \
  --input /path/to/kit/examples/molecule.json

minimol-predict-v2 /path/to/kit \
  --profile rna-fp32-ensemble \
  --input /path/to/kit/examples/rna.json
```

The same profiles are available from Python:

```python
import json
from pathlib import Path
from minimol.runtime_v2 import load_profile

kit = Path("/path/to/kit")
model = load_profile(kit, "solv-single")
payload = json.loads((kit / "examples/molecule.json").read_text())
predictions = model.predict(payload)
```

Molecule, GB1, and RNA profiles have separate input contracts. The runtime validates
the model manifest and supported context. Examples illustrate the interface;
they are not new experimental measurements.

For the separate six-endpoint CYP bundle, create `molecule.json`:

```json
{"endpoint": "cyp3a4_veith", "smiles": ["CCO", "CC(=O)Oc1ccccc1C(=O)O"]}
```

```bash
minimol-cyp /path/to/cyp-bundle --input molecule.json --out predictions.json
```

Default CYP inference uses the fixed three-seed mean; `--single` selects seed11.
Invalid SMILES receive an explicit validity flag and TRAIN-prior fallback.
Use a new output path for each run.

## Train on your own CSV

Bring measured molecular data or explicit numeric features. The CSV lab checks group
splits, compares constant/linear/ExtraTrees models on validation, and saves portable
models, predictions and an experiment journal:

```bash
minimol-lab train measurements.csv --target logS --task regression --smiles smiles --units logS --out artifacts/lab/solubility-01
minimol-lab predict artifacts/lab/solubility-01 --csv new_molecules.csv --out artifacts/lab/predictions.json
minimol-lab runs --root artifacts/lab
```

Regression and binary classification are supported; no test set is used to select the
model. Inspect, compare and exact-source reproduction commands are also available.
[CSV lab guide](docs/CSV_Lab_v1.md).

## Research with an agent

The research workflow is:

**Choose data → lock inputs → prepare data → train → compare → verify → package.**

The typed runner separates planning from execution and saves run receipts:

```bash
minimol-research tools
minimol-research plan request.json --out artifacts/my-plan
minimol-research run request.json --out artifacts/my-run
```

`request.json` must follow a supported operation's schema and reference actual inputs.
This is process orchestration for an external agent, not an autonomous agent model
or a security sandbox. No actor or REINFORCE component is required.

The new [RNA agent workflows](docs/Agent_RNA_Workflows_v1.md) connect recorded
dataset paths/terms, byte verification, bundle input schemas, both RNA families'
single/ensemble inference and native replay. Two resumable sessions completed
23 jobs; one fixed training recipe also reproduced the original weights exactly.
These are verified scripted workflows, not independent-agent scientific validation.

Start with [research contracts](docs/Research_Contracts_v1.md),
[training-data export and scoring](docs/Research_Training_Data_v1.md), and
[the environment plan](docs/Research_Environment_Plan.md).
Agents continuing project work should read [AGENT_TASK.md](AGENT_TASK.md).

## What the results show

**New shared RNA stability model:** test macro-standardized MAE **0.59627 vs 0.60385** for two matched separate ensembles — **1.26% lower**, with the primary paired group interval below zero. Shared weights for both species total **74,286 vs 148,572 parameters**. Human MAE **0.58220 vs 0.59166**; mouse **0.60838 vs 0.61407**, with the mouse secondary adjusted interval crossing zero. This uses our own Saluki-data split, not original Saluki model predictions or a literature SOTA comparison. [Data, model, protocol and CLI](docs/RNA_Stability_v1.md).

**New full-context RNA pilot:** 20,633 parameters per model; fixed three-seed mean MAE **0.67234 vs 0.75826** for VAL-selected ExtraTrees on our gene/exact-region heldout split — **11.33% lower**, paired group interval below zero. This is a distinct Sugimoto2022 task using observed UTR/CDS/3UTR context, not independent confirmation of the old eGFP model or literature SOTA. [Results and native inference](docs/Full_Context_RNA_v1.md).

**Transfer limitation, now measured:** the frozen model failed zero-shot PERSIST ranking: Spearman **−0.141 vs +0.104** for ExtraTrees. All 203 records form only two connected region groups; no independent-confirmation claim is made. [Frozen diagnostic and development plan](docs/RNA_Context_Transfer_v1.md).

**Compact RNA:** the 37k-parameter model achieved reserved N50 test MAE
**0.51799 vs 0.53356** for our reference, a **2.92% reduction** with **12.78× fewer
parameters**. N25 was a tie. Compact/reference training budgets were 90/30 epochs;
this is a same-study comparison, not independent-lab or original-author-weight superiority.
[Protocol and results](docs/RNA_Castillo_Fresh_Models_v1.md).

**GB1:** the 19k rank-recipe model achieved test Spearman **0.67483 vs 0.59603**
for the matched HGB reference; its fixed ensemble reached **0.67727**.
This is a previously consumed, assay-specific benchmark, not generalization to unseen proteins.
[Protocol and results](docs/GB1_Rank_Recipe_v1.md).

**CYP:** full archived-test assessment covers **7,917 rows across six endpoints**.
The ensembles improve the primary point metric over validation-selected ExtraTrees
on **four of six** endpoints. **No positive gain survives the six-endpoint statistical
adjustment**, and CYP2D6 inhibition is significantly worse under that adjustment.
[All six comparisons](docs/CYP_Canonical_Models_v1.md).

**Engineering verification:** a fresh CPU environment installed 35 dependency packages;
all nine kit profiles and six CYP CLI endpoints reproduced predictions exactly.
A separate source/data restoration reproduced the data manifest and completed three
fresh CPU fits while test-label access was blocked. These checks establish
reproducibility within their scope, not additional biological accuracy.
[Installation and reproduction](docs/Clean_CPU_Installation_v1.md).

There is no established overall superiority over Carbon-X, Malinois, or large language
models. Independent cohorts, external-user pilots, and end-to-end agent evaluation
remain priorities. [Current release evidence and next steps](docs/Release_Candidate_Evidence_v1.md).

**Measured CPU inference:** all 21 kit/CYP modes passed fresh-process resource checks
on one Linux machine. The benchmark records startup, full native API latency, batch
throughput and whole-process peak RSS; it is not a biological-quality or competitor
speed comparison. [Methodology](docs/CPU_Performance_v1.md).

[Release preview](docs/Release_Preview_v1.md): separate checked code/data/weights/runtime
assets with a standard-library verifier. Prepared locally; public hosting and independent
scientific/user validation remain pending.

## Repository layout

```text
src/minimol/   Models, data adapters, training, evaluation, and inference
configs/       Versioned source, task, model, rights, and experiment manifests
scripts/       Experiment entry points, reproduction, and publication checks
tests/         Unit and integration checks
docs/          Guides, protocols, results, and research history
LICENSES/      Source attribution and scoped rights reviews
```

Raw data, downloaded third-party models, trained weights, and experiment outputs
belong in ignored local directories such as `data/`, `models/`, and `artifacts/`.

## Documentation

- [Data Hub](docs/DATA_HUB.md) — source catalog, data preparation, and baseline workflows.
- [Research kit](docs/Research_Kit_v2.md) — profiles, packaging, and inference contracts.
- [Clean CPU reproduction](docs/Clean_CPU_Installation_v1.md) — installation, data restore, and fresh training.
- [Release evidence](docs/Release_Candidate_Evidence_v1.md) — completed checks and remaining work.
- [Current execution queue](configs/research/bio_next_stage_v42.json) and
  [model registry](configs/hub/model_series_v46.json).
- [Repository organization](docs/Repository_Layout.md) and
  [historical README](docs/README_History_2026_12.md) — older experiments are retained for context.

## Development and publication

```bash
python -m pytest -q tests/unit/test_cyp_binary.py tests/unit/test_cyp_runtime_guards.py tests/unit/test_runtime_v2.py
make git-hygiene
python scripts/check_repository_hygiene.py --history
```

The focused tests above cover CYP contracts, integrity guards, and portable runtime behavior.
Additional tests live under `tests/`; some need optional dependencies or local artifacts.

The original repository history still contains a historical `:memory:.ses` database
and **must not be treated as publication-clean**. A separately checked Git-free source
export is prepared locally; making that export does not repair the original history.
Data and weights are packaged separately. No public upload is implied.

## Licensing

Project code is licensed under [Apache-2.0](LICENSE). Reviewed own-weight candidates
use [Apache-2.0](LICENSE-WEIGHTS) within the explicit scope of
[the weight policy](configs/rights/model_weights_v11.json) and [weight notices](WEIGHTS_NOTICE.md).

Datasets, third-party code, and pretrained weights retain their original terms.
Source reviews are endpoint-specific; `LOCAL_USE` is not a license grant, and some
sources remain on hold. Dataset paths and terms are maintained in [DATASETS.md](DATASETS.md)
and [LICENSES/](LICENSES/); resolving source records is project maintenance, not a user onboarding step.

Minimol is for research. Its predictions are not validated clinical decisions.
