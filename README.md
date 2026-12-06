<div align="center">

# Minimol

**English** · [Русский](README.ru.md)

**Compact models. Traceable data. Reproducible research.**

A research environment for molecules and biology — built for researchers and coding agents.

[Get started](#get-started) · [Models](#models-and-tasks) · [Results](#what-the-results-show) · [Documentation](#documentation)

**Research preview · Local model packages · Apache-2.0 code**

</div>

---

Minimol brings together source-aware datasets, compact task-specific models, training recipes,
and tools for running auditable experiments. Use it to predict molecular properties, study
biological sequences, train a new model, or give an external agent a reproducible research workflow.

The project includes trained ML models, LoRA experiments, and image/text research pilots.
Capabilities and evidence are task-specific: this is an active research repository, with
working local packages rather than a published universal biology model.

## What you can do

- **Find and prepare data.** Browse a versioned source catalog; review source terms;
  lock inputs by checksum; build task-specific datasets with identity and split checks.
- **Run compact models.** Predict with molecular, protein, RNA, and DNA specialists
  using explicit input schemas and saved preprocessing.
- **Train and compare.** Run supervised models and matched controls, inspect validation
  and test results, and preserve checkpoints, predictions, and negative findings.
- **Adapt language models.** Use completion-only LoRA training, native reload, generation,
  and numeric scoring against measured-task contracts.
- **Work through an agent.** Discover typed operations, plan a run, execute it, and inspect
  saved artifacts. Research sessions support dependencies, budgets, and resume/cancel.

The catalog contains **54 source/task entries**; this is not a count of downloaded or
training-cleared datasets. The research interface exposes **279 typed operations**;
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
minimol-hub list
minimol-hub models
minimol-research tools
```

These commands inspect local metadata. Fetching data, training, and inference require
the corresponding reviewed sources, prepared inputs, or model packages.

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

## Research with an agent

The research workflow is:

**Review source → lock inputs → prepare data → train → compare → verify → package.**

The typed runner separates planning from execution and saves run receipts:

```bash
minimol-research tools
minimol-research plan request.json --out artifacts/my-plan
minimol-research run request.json --out artifacts/my-run
```

`request.json` must follow a supported operation's schema and reference actual inputs.
This is process orchestration for an external agent, not an autonomous agent model
or a security sandbox. No actor or REINFORCE component is required.

Start with [research contracts](docs/Research_Contracts_v1.md),
[training-data export and scoring](docs/Research_Training_Data_v1.md), and
[the environment plan](docs/Research_Environment_Plan.md).
Agents continuing project work should read [AGENT_TASK.md](AGENT_TASK.md).

## What the results show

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
- [Current execution queue](configs/research/bio_next_stage_v35.json) and
  [model registry](configs/hub/model_series_v44.json).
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
[the weight policy](configs/rights/model_weights_v9.json) and [weight notices](WEIGHTS_NOTICE.md).

Datasets, third-party code, and pretrained weights retain their original terms.
Source reviews are endpoint-specific; `LOCAL_USE` is not a license grant, and some
sources remain on hold. Consult [LICENSES/](LICENSES/) before fetching, training,
redistributing, or making release claims.

Minimol is for research. Its predictions are not validated clinical decisions.
