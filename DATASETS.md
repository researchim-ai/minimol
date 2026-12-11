# Datasets

Explicit source links, local file paths, and recorded usage terms for Minimol.
The project maintains these records; users do not need a separate source-review workflow.
Data files stay outside Git. This page lists locations, not bundled datasets.

New [Mycena development and original RefSeq references](configs/data/mycena_development_v1.json)
have a separate `minimol-data --manifest` index, exact URLs/paths/hashes and
[recorded source notices](LICENSES/Mycena_Development_v1.md). Mycena is validation
only; the Pseudomassariella assessment source remains unopened. The original
FASTA/GFF agree exactly with all 32 selected packed windows and binary CDS labels.
See the [benchmark and training report](docs/Mycena_Development_and_Multicohort_v5.md).

New [Basidiomycota TRAIN sources](configs/data/gene_basidio_downloads_v7.json)
record three exact local paths, upstream URLs, hashes and source notices in a
standalone data-access manifest. Only metadata-selected Agaricomycetes rows
enter the5120-window TRAIN. The [data/capacity report](docs/Gene_Basidio_Data_and_Capacity_v7.md)
records signed-label validation, coverage and development limits. Desarmillaria
and Pseudomassariella remain metadata-only reserved sources.

New [GFP fluorescence pilot sources](configs/data/fluoro_transfer_v1.json)
record five pinned mixed DMS shards and the three selected measured assays.
[Source terms](LICENSES/Fluoro_Transfer_v1.md) distinguish ProteinGym distribution,
the original article and the author's separately licensed repository. Explicit
TRAIN/inner-validation/cold roles are in the [pilot protocol](configs/research/fluoro_transfer_v1.json).

The [Sarkisyan2016 GFP external-assessment index](configs/data/fluoro_external_v1.json)
reuses the pinned DMS snapshots with explicit evaluation-only scope. One exact
previous-cohort sequence was excluded before numeric assessment; the remaining
51,713variants are now a consumed evaluation cohort. [Protocol/results](docs/Fluoro_External_Assessment_v1.md).

## Open the data index

From the repository root, after installation:

```bash
minimol-data list --available
minimol-data show rna.castillohair2024
minimol-data show tdc.cyp3a4_veith
minimol-data verify tdc.cyp3a4_veith
```

`show` returns exact relative and absolute paths, file roles, SHA256 checksums,
recorded license/attribution, and direct file URLs where present. `verify` compares
local bytes to the recorded hashes. It does not open or decode test targets as tables.
`list --available` only includes sources with an actual data file at this root;
a report.json receipt by itself does not count. Availability is checked locally,
not asserted from a previously saved report.

## Retrieve a pinned upstream file

```bash
minimol-data show b3db.author_v1
minimol-data fetch b3db.author_v1 --asset file2
```

The asset key is shown by `show`; file2 is the B3DB classification table in this
index. Downloads require HTTPS and a recorded SHA256, verify the result, and
preserve any differing existing file. Matching cached files need no network.
There is no interactive license confirmation. Downloading does not train a model
or modify the recorded task protocol. Raw source files may still require the
existing task-specific preparation recipe before training.

On an uninstalled checkout, use `PYTHONPATH=src .venv/bin/python -m minimol.data_access`
instead of `minimol-data`. To use another cache root:

```bash
minimol-data --root /path/to/checkout show rna.castillohair2024
```

The machine-readable index is [configs/data/access_v3.json](configs/data/access_v3.json).
It covers all 58 source/task entries in the current catalog. Some are source references
or incomplete acquisitions, so the complete catalog is not a claim that every dataset
has been downloaded. Direct file URLs are taken from pinned, recorded source metadata;
this index does not claim that every upstream server is currently reachable.

Prepared split paths below are task-specific. Keep train, validation and test roles;
`test_reference.csv` contains already-consumed public benchmark labels, not training data.
Licenses and known restrictions are recorded alongside each source. Existing training
restrictions remain represented in the source policies; they are not delegated to an
interactive user approval. An internal LOCAL_USE status does not replace a data license.

## File locations by domain

New RNA stability sources, CC-BY-4.0 with original-study and redistribution attribution:

- `rna.saluki2022.human`: `data/raw/rna_stability_v1/rnahl-saluki-human.parquet`,
  12,939 records. [Pinned file](https://huggingface.co/datasets/morrislab/rnahl-saluki-human/resolve/b2ed8742f21349b293759db554534bf170759251/rnahl-saluki-human.parquet).
- `rna.saluki2022.mouse`: `data/raw/rna_stability_v1/rnahl-saluki-mouse.parquet`,
  13,723 records. [Pinned file](https://huggingface.co/datasets/morrislab/rnahl-saluki-mouse/resolve/032d07a948794118bdacf282a1d9e075c530f40f/rnahl-saluki-mouse.parquet).

These targets are species-specific aggregated stability PCA scores, **not hours**.
SHA256 values, source terms and transformations: [source notice](LICENSES/RNA_Saluki_2022_Source_v1.md).
Use `minimol-data show rna.saluki2022.human` or `verify` for the exact local path/hash.

### molecule

#### `tdc.ames`

TDC ames

Source: [tdc.ames](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/ames/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ames/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ames/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ames/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ames/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#ames`.

#### `tdc.bbb_martins`

TDC bbb_martins

Source: [tdc.bbb_martins](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/bbb_martins/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bbb_martins/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bbb_martins/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bbb_martins/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bbb_martins/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#bbb_martins`.

#### `tdc.bioavailability_ma`

TDC bioavailability_ma

Source: [tdc.bioavailability_ma](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/bioavailability_ma/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bioavailability_ma/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bioavailability_ma/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bioavailability_ma/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/bioavailability_ma/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#bioavailability_ma`.

#### `tdc.caco2_wang`

TDC caco2_wang

Source: [tdc.caco2_wang](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/caco2_wang/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/caco2_wang/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/caco2_wang/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/caco2_wang/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/caco2_wang/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#caco2_wang`.

#### `tdc.clearance_hepatocyte_az`

TDC clearance_hepatocyte_az

Source: [tdc.clearance_hepatocyte_az](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/clearance_hepatocyte_az/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_hepatocyte_az/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_hepatocyte_az/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_hepatocyte_az/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_hepatocyte_az/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#clearance_hepatocyte_az`.

#### `tdc.clearance_microsome_az`

TDC clearance_microsome_az

Source: [tdc.clearance_microsome_az](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/clearance_microsome_az/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_microsome_az/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_microsome_az/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_microsome_az/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/clearance_microsome_az/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#clearance_microsome_az`.

#### `tdc.cyp2c9_substrate_carbonmangels`

TDC cyp2c9_substrate_carbonmangels

Source: [tdc.cyp2c9_substrate_carbonmangels](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/cyp2c9_substrate_carbonmangels/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_substrate_carbonmangels/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_substrate_carbonmangels/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_substrate_carbonmangels/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_substrate_carbonmangels/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#cyp2c9_substrate_carbonmangels`.

#### `tdc.cyp2c9_veith`

TDC cyp2c9_veith

Source: [tdc.cyp2c9_veith](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/cyp2c9_veith/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_veith/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_veith/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_veith/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2c9_veith/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#cyp2c9_veith`.

#### `tdc.cyp2d6_substrate_carbonmangels`

TDC cyp2d6_substrate_carbonmangels

Source: [tdc.cyp2d6_substrate_carbonmangels](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/cyp2d6_substrate_carbonmangels/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_substrate_carbonmangels/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_substrate_carbonmangels/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_substrate_carbonmangels/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_substrate_carbonmangels/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#cyp2d6_substrate_carbonmangels`.

#### `tdc.cyp2d6_veith`

TDC cyp2d6_veith

Source: [tdc.cyp2d6_veith](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/cyp2d6_veith/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_veith/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_veith/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_veith/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp2d6_veith/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#cyp2d6_veith`.

#### `tdc.cyp3a4_substrate_carbonmangels`

TDC cyp3a4_substrate_carbonmangels

Source: [tdc.cyp3a4_substrate_carbonmangels](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/cyp3a4_substrate_carbonmangels/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_substrate_carbonmangels/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_substrate_carbonmangels/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_substrate_carbonmangels/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_substrate_carbonmangels/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#cyp3a4_substrate_carbonmangels`.

#### `tdc.cyp3a4_veith`

TDC cyp3a4_veith

Source: [tdc.cyp3a4_veith](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/cyp3a4_veith/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_veith/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_veith/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_veith/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/cyp3a4_veith/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#cyp3a4_veith`.

#### `tdc.dili`

TDC dili

Source: [tdc.dili](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/dili/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/dili/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/dili/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/dili/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/dili/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#dili`.

#### `tdc.half_life_obach`

TDC half_life_obach

Source: [tdc.half_life_obach](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/half_life_obach/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/half_life_obach/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/half_life_obach/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/half_life_obach/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/half_life_obach/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#half_life_obach`.

#### `tdc.herg`

TDC herg

Source: [tdc.herg](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/herg/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/herg/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/herg/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/herg/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/herg/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#herg`.

#### `tdc.hia_hou`

TDC hia_hou

Source: [tdc.hia_hou](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/hia_hou/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/hia_hou/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/hia_hou/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/hia_hou/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/hia_hou/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#hia_hou`.

#### `tdc.ld50_zhu`

TDC ld50_zhu

Source: [tdc.ld50_zhu](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/ld50_zhu/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ld50_zhu/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ld50_zhu/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ld50_zhu/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ld50_zhu/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#ld50_zhu`.

#### `tdc.lipophilicity_astrazeneca`

TDC lipophilicity_astrazeneca

Source: [tdc.lipophilicity_astrazeneca](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/lipophilicity_astrazeneca/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/lipophilicity_astrazeneca/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/lipophilicity_astrazeneca/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/lipophilicity_astrazeneca/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/lipophilicity_astrazeneca/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#lipophilicity_astrazeneca`.

#### `tdc.pgp_broccatelli`

TDC pgp_broccatelli

Source: [tdc.pgp_broccatelli](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/pgp_broccatelli/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/pgp_broccatelli/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/pgp_broccatelli/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/pgp_broccatelli/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/pgp_broccatelli/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#pgp_broccatelli`.

#### `tdc.ppbr_az`

TDC ppbr_az

Source: [tdc.ppbr_az](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/ppbr_az/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ppbr_az/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ppbr_az/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ppbr_az/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/ppbr_az/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#ppbr_az`.

#### `tdc.solubility_aqsoldb`

TDC solubility_aqsoldb

Source: [tdc.solubility_aqsoldb](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: CC-BY-4.0 publisher dataset declaration.

- `data/processed/tdc_admet/solubility_aqsoldb/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/solubility_aqsoldb/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/solubility_aqsoldb/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/solubility_aqsoldb/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/solubility_aqsoldb/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#solubility_aqsoldb`.

#### `tdc.vdss_lombardo`

TDC vdss_lombardo

Source: [tdc.vdss_lombardo](https://tdcommons.ai/benchmark/admet_group/overview/). License/terms: Ambiguous dataset notice;clarification required.

- `data/processed/tdc_admet/vdss_lombardo/data.parquet` — data
- `artifacts/admet_canonical_v1/prepare_agent_run/data/vdss_lombardo/train.csv` — train
- `artifacts/admet_canonical_v1/prepare_agent_run/data/vdss_lombardo/validation.csv` — validation
- `artifacts/admet_canonical_v1/prepare_agent_run/data/vdss_lombardo/test_inputs.csv` — test_inputs
- `artifacts/admet_canonical_v1/prepare_agent_run/data/vdss_lombardo/test_reference.csv` — test_reference

Terms record: `configs/rights/tdc_admet_v1.json#vdss_lombardo`.

#### `nih.tox21_panel`

Tox21 challenge: multi-assay compound panel

Source: [nih.tox21_panel](https://tripod.nih.gov/tox21/challenge/data.jsp). License/terms: unverified.

Source reference only; no data file is indexed yet.

Terms record: `https://tripod.nih.gov/tox21/challenge/data.jsp`.

#### `epa.toxcast_panel`

EPA ToxCast: assay-resolved bioactivity panel

Source: [epa.toxcast_panel](https://www.epa.gov/comptox-tools/exploring-toxcast-data). License/terms: unverified.

Source reference only; no data file is indexed yet.

Terms record: `https://www.epa.gov/comptox-tools/exploring-toxcast-data`.

#### `nih.tox21_training2014`

NIH Tox21 challenge original TRAINING-only panel

Source: [nih.tox21_training2014](https://tripod.nih.gov/tox21/challenge/download?id=tox21_10k_data_allsdf&sec=). License/terms: NIH public training-data terms with third-party caveats; LOCAL_USE research review.

- `data/raw/tox21_panel_v1/official_training.zip` — data

Terms record: `LICENSES/Tox21_Training_Panel_Attribution.md`.

#### `davis.bind_precision_pilot`

Davis WT binding and matched canonical point-mutant delta pilot

Source: [davis.bind_precision_pilot](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data/davis). License/terms: Author repository no data license;narrow LOCAL_USE,not blanket CC-BY or redistribution approval.

- `data/raw/davis_pilot_v1/ligands_iso.txt` — raw
- `data/raw/davis_pilot_v1/proteins.txt` — raw
- `data/raw/davis_pilot_v1/drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt` — raw

Terms record: `LICENSES/Davis_Bind_Precision_Review.md`.

#### `b3db.author_v1`

Author B3DB classification/logBB source;label-free overlap audit

Source: [b3db.author_v1](https://github.com/theochem/B3DB). License/terms: CC0-1.0 explicit author data statement.

- `data/raw/b3db_release_v1/B3DB/B3DB_classification.tsv` — raw; [direct file](https://raw.githubusercontent.com/theochem/B3DB/75dab1cc607bb7a03f3de5c576cffd223e767844/B3DB/B3DB_classification.tsv); asset `file2`
- `data/raw/b3db_release_v1/B3DB/B3DB_classification_external.tsv` — raw; [direct file](https://raw.githubusercontent.com/theochem/B3DB/75dab1cc607bb7a03f3de5c576cffd223e767844/B3DB/B3DB_classification_external.tsv); asset `file3`
- `data/raw/b3db_release_v1/B3DB/B3DB_regression.tsv` — raw; [direct file](https://raw.githubusercontent.com/theochem/B3DB/75dab1cc607bb7a03f3de5c576cffd223e767844/B3DB/B3DB_regression.tsv); asset `file4`

Terms record: `LICENSES/B3DB_Release_Source_Review_v1.md`.

#### `bigsolv2.metadata`

BigSolDB 2.0: A Comprehensive Dataset of Solubility Values for Organic Compounds in Organic Solvents and Water at Various Temperatures

Source: [bigsolv2.metadata](https://zenodo.org/records/15094979). License/terms: CC-BY-4.0 (publisher record;endpoint scope review pending).

Source reference only; no data file is indexed yet.

Terms record: `artifacts/solubility_source_candidates_v1/15094979.json`.

#### `bigsolv22.metadata`

BigSolDB2.2 measured context source and protocol tables

Source: [bigsolv22.metadata](https://zenodo.org/records/22648301). License/terms: CC-BY-4.0 publisher declaration.

- `data/raw/bigsolv22_v1/BigSolDBv2.2.csv` — raw; [direct file](https://zenodo.org/api/records/22648301/files/BigSolDBv2.2.csv/content); asset `file2`
- `data/raw/bigsolv22_v1/BigSolDBv2.2_methods.csv` — raw; [direct file](https://zenodo.org/api/records/22648301/files/BigSolDBv2.2_methods.csv/content); asset `file3`
- `data/raw/bigsolv22_v1/BigSolDBv2.2_solid_forms.csv` — raw; [direct file](https://zenodo.org/api/records/22648301/files/BigSolDBv2.2_solid_forms.csv/content); asset `file4`

Terms record: `LICENSES/BigSolDB22_Source_Review_v1.md`.

#### `solprop12.metadata`

SolProp Dataset for: Predicting Solubility Limits of Organic Solutes for a Wide Range of Solvents and Temperatures

Source: [solprop12.metadata](https://zenodo.org/records/5970538). License/terms: CC-BY-4.0 (publisher record;endpoint scope review pending).

Source reference only; no data file is indexed yet.

Terms record: `artifacts/solubility_source_candidates_v1/5970538.json`.

#### `mixturesoldb.metadata`

MixtureSolDB v3 measured binary solvent mixtures

Source: [mixturesoldb.metadata](https://zenodo.org/records/18660057). License/terms: CC-BY-4.0 publisher declaration.

- `data/raw/mixturesol_v1/MixtureSolDB.csv` — raw; [direct file](https://zenodo.org/api/records/18660057/files/MixtureSolDB.csv/content); asset `file2`

Terms record: `LICENSES/MixtureSolDB_Source_Review_v1.md`.

### sequence

#### `kircher.satmut2019`

Kircher2019 measured variant effects

Source: [kircher.satmut2019](https://kircherlab.bihealth.org/satMutMPRA/). License/terms: Published-data terms with attribution; article CC-BY-4.0.

- `data/processed/satmut_decision_v1/variants.parquet` — data

Terms record: `LICENSES/data_registry.csv#kircher2019_satmut`.

#### `ncbi.refseq`

NCBI RefSeq assemblies and annotations

Source: [ncbi.refseq](https://www.ncbi.nlm.nih.gov/refseq/). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `sample.utr2019`

Sample2019 5UTR translation

Source: [sample.utr2019](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `agarwal.lentimpra`

Agarwal2025 lentiMPRA

Source: [agarwal.lentimpra](https://www.ncbi.nlm.nih.gov/geo/). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `geo.sample2019_egfp_unmod_rep2`

Sample2019 directional RNA 5UTR, eGFP unmodified U replicate2

Source: [geo.sample2019_egfp_unmod_rep2](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130436/suppl/GSM3130436_egfp_unmod_2.csv.gz). License/terms: GEO public data terms; third-party rights caveat; local research only.

- `data/raw/hub_rna_v1/GSM3130436_egfp_unmod_2.csv.gz` — data; [direct file](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130436/suppl/GSM3130436_egfp_unmod_2.csv.gz); asset `file1`

Terms record: `LICENSES/Sample2019_GEO_Attribution.md`.

#### `geo.sample2019_egfp_unmod_rep1`

Sample2019 directional RNA eGFP unmodified U replicate1: transfer evaluation

Source: [geo.sample2019_egfp_unmod_rep1](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130435/suppl/GSM3130435_egfp_unmod_1.csv.gz). License/terms: GEO public data terms;submitter rights caveat;local research only.

- `data/raw/rna_transfer_v1/GSM3130435_egfp_unmod_1.csv.gz` — data; [direct file](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130435/suppl/GSM3130435_egfp_unmod_1.csv.gz); asset `file1`

Terms record: `LICENSES/Sample2019_Replicate1_Attribution.md`.

#### `geo.sample2019_designed_library`

Sample2019 designed/human/SNV eGFP library: reviewed zero-shot evaluation only

Source: [geo.sample2019_designed_library](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130443/suppl/GSM3130443_designed_library.csv.gz). License/terms: GEO public data terms; submitter caveat; bounded local zero-shot evaluation only.

- `data/raw/rna_designed_v1/GSM3130443_designed_library.csv.gz` — data; [direct file](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130443/suppl/GSM3130443_designed_library.csv.gz); asset `file1`

Terms record: `LICENSES/Sample2019_Designed_Evaluation_Review.md`.

#### `geo.sample2019_variable_length`

Sample2019 variable-length 25-100nt RNA: reviewed grouped data task

Source: [geo.sample2019_variable_length](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4084nnn/GSM4084997/suppl/GSM4084997_varying_length_25to100.csv.gz). License/terms: GEO public data terms;submitter rights caveat;bounded task-specific local research/training.

- `data/raw/rna_variable_v1/GSM4084997_varying_length_25to100.csv.gz` — data; [direct file](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4084nnn/GSM4084997/suppl/GSM4084997_varying_length_25to100.csv.gz); asset `file1`

Terms record: `LICENSES/Sample2019_Pretrained_RNA_Review.md`.

#### `refseq.cds_bsub168`

Bacillus subtilis168 reference CDS annotations

Source: [refseq.cds_bsub168](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000009045.1/). License/terms: NCBI source/submitter terms,narrow LOCAL_USE;not blanket CC0 or public release approval.

- `data/raw/refseq_cds_pilot_v1/GCF_000009045.1_ASM904v1_genomic.fna.gz` — data
- `data/raw/refseq_cds_pilot_v1/GCF_000009045.1_ASM904v1_genomic.gff.gz` — annotation

Terms record: `LICENSES/RefSeq_CDS_Pilot_Review.md`.

#### `refseq.cds_blichen_dsm13`

Bacillus licheniformisDSM13 reference CDS annotations

Source: [refseq.cds_blichen_dsm13](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000011645.1/). License/terms: NCBI source/submitter terms,narrow LOCAL_USE;not blanket CC0 or public release approval.

- `data/raw/refseq_cds_pilot_v1/GCF_000011645.1_ASM1164v1_genomic.fna.gz` — data
- `data/raw/refseq_cds_pilot_v1/GCF_000011645.1_ASM1164v1_genomic.gff.gz` — annotation

Terms record: `LICENSES/RefSeq_CDS_Pilot_Review.md`.

#### `rna.castillohair2024`

Castillo-Hair2024 fully random end N25/N50 measured MRL

Source: [rna.castillohair2024](https://zenodo.org/records/11398662). License/terms: CC-BY-4.0 explicit author data record.

- `data/raw/rna_castillo2024_v1/Fig_S13.csv` — raw
- `data/raw/rna_castillo2024_v1/Fig_S14.csv` — raw
- `artifacts/rna_castillo_training_v1/prepare_agent_run/data/train_inputs.parquet` — train_inputs
- `artifacts/rna_castillo_training_v1/prepare_agent_run/data/train_labels.parquet` — train_labels
- `artifacts/rna_castillo_training_v1/prepare_agent_run/data/validation_inputs.parquet` — validation_inputs
- `artifacts/rna_castillo_training_v1/prepare_agent_run/data/validation_labels.parquet` — validation_labels
- `artifacts/rna_castillo_training_v1/prepare_agent_run/data/future_test_inputs.parquet` — future_test_inputs

Terms record: `LICENSES/CastilloHair2024_RNA_Source_Review_v1.md`.

#### `rna.castillohair2024.fixed_end_cells`

Castillo-Hair2024 fixed-end HepG2/T-cell MRL source review

Source: [rna.castillohair2024.fixed_end_cells](https://zenodo.org/records/11398662). License/terms: CC-BY-4.0 author data record;schema and measured-table review pending.

Source reference only; no data file is indexed yet.

Terms record: `LICENSES/CastilloHair2024_Cell_Transfer_Review_v1.md`.

### molecule_target

#### `chembl.egfr_ic50`

ChEMBL37 EGFR single binding assay IC50

Source: [chembl.egfr_ic50](https://www.ebi.ac.uk/chembl/). License/terms: CC-BY-SA-3.0.

Source reference only; no data file is indexed yet.

Terms record: `https://www.ebi.ac.uk/chembl/`.

#### `chembl.bioactivity`

ChEMBL full bioactivity catalog

Source: [chembl.bioactivity](https://www.ebi.ac.uk/chembl/). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `bindingdb.affinity`

BindingDB experimental binding

Source: [bindingdb.affinity](https://www.bindingdb.org/). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `pubchem.bioassay`

PubChem BioAssay

Source: [pubchem.bioassay](https://pubchem.ncbi.nlm.nih.gov/). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `chembl.egfr_ic50_5736995`

ChEMBL37 EGFR IC50 assay CHEMBL5736995

Source: [chembl.egfr_ic50_5736995](https://www.ebi.ac.uk/chembl/). License/terms: CC-BY-SA-3.0.

- `data/raw/hub_v2/chembl_egfr_5736995/snapshot.json` — data

Terms record: `https://www.ebi.ac.uk/chembl/`.

### protein

#### `proteingym.dms`

ProteinGym variant fitness assays

Source: [proteingym.dms](https://github.com/OATML-Markslab/ProteinGym). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `proteingym.gb1_wu2016`

Measured GB1 four-site fitness (ProteinGym/Wu2016)

Source: [proteingym.gb1_wu2016](https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1). License/terms: ProteinGym MIT distribution and original CC-BY article; narrow LOCAL_USE, no public release approval.

- `data/raw/gb1_proteingym_v1/assay.parquet` — data
- `data/raw/gb1_proteingym_v1/source_shard.parquet` — raw_mixed_assay_shard; [direct file](https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1/resolve/1ea2aa10a328cc085b64328e790c54755fe32b10/DMS_substitutions/train-00004-of-00005.parquet); asset `file2`

Terms record: `LICENSES/ProteinGym_GB1_Review.md`.

### reaction

#### `retroenv.curated`

LiteFold RetroEnv Curated

Source: [retroenv.curated](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated). License/terms: unverified for this hub recipe.

Source reference only; no data file is indexed yet.

#### `retroenv.corpus_train_witness_v2`

RetroEnv frozen corpus/stock and TRAIN-only witness source

Source: [retroenv.corpus_train_witness_v2](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated). License/terms: CC-BY-4.0 data;no upstream code executed or vendored,LOCAL_USE.

- `data/raw/retroenv_runtime_v2/library/reactions.jsonl.gz` — raw; [direct file](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/59e54ce336297dca637e0d69b6b71eddd1c6c820/library/reactions.jsonl.gz?download=true); asset `file2`
- `data/raw/retroenv_runtime_v2/stocks/paroutes-archive-leaves.smi` — raw; [direct file](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/59e54ce336297dca637e0d69b6b71eddd1c6c820/stocks/paroutes-archive-leaves.smi?download=true); asset `file3`
- `data/raw/retroenv_runtime_v2/tasks-private/train.jsonl` — raw; [direct file](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/59e54ce336297dca637e0d69b6b71eddd1c6c820/tasks-private/train.jsonl?download=true); asset `file4`

Terms record: `LICENSES/Retro_Corpus_Verifier_Review.md`.

#### `retroenv.visible_templates_v1`

RetroEnv train-visible aggregate SMARTS dictionary

Source: [retroenv.visible_templates_v1](https://huggingface.co/datasets/LiteFold/RetroEnv-Curated). License/terms: CC-BY-4.0 data,retain attribution;LOCAL_USE combined artifacts.

- `data/raw/retro_visible_templates_v1/templates-visible.json` — data

Terms record: `LICENSES/Retro_Visible_Template_Pilot_Review.md`.

### image_text

#### `medmnist.blood28`

BloodMNIST28RGB eight measured cell-type categories

Source: [medmnist.blood28](https://zenodo.org/records/10519652). License/terms: CC-BY-4.0 with source attribution;combined model kept LOCAL_USE.

- `data/raw/bloodmnist_v1/bloodmnist.npz` — data; [direct file](https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1); asset `file1`

Terms record: `LICENSES/BloodMNIST_Local_Review.md`.

## External measured RNA cohorts

- `rna.persistseq2022`: `data/raw/rna_external_v1/mrl-hl-lbkwk.parquet` — 203 constructs, MRL and half-life; [pinned source](https://huggingface.co/datasets/morrislab/mrl-hl-lbkwk).
- `rna.sugimoto2022`: `data/raw/rna_external_v1/mrl-sugimoto.parquet` — 11,693 transcript records, MRL; [pinned source](https://huggingface.co/datasets/morrislab/mrl-sugimoto).

Both have recorded CC-BY-4.0 terms and direct SHA256-pinned downloads via
`minimol-data fetch SOURCE_ID --asset file1`. [Source attribution](LICENSES/RNA_External_2022_Source_Review_v1.md).
[Input-audit results and scope](docs/RNA_External_Data_v1.md). These are full-mRNA/context-transfer datasets, not ready-made confirmation of the frozen UTR-only model.

## Measured short-domain protein stability

Expanded measured cohort: [MegaScale source paths/CC-BY-4.0 notice](configs/data/megascale_expansion_v1.json),
`data/raw/megascale_expansion_v1/dataset3.parquet` (233,585,731bytes, pinnedSHA256).
After grouping and excluding all components connected to the previous64contexts:
TRAIN219references/223,085variants; validation10/14,651; fresh TEST14/22,281 inputs only.
Prepared tables: `artifacts/megascale_expansion_v1/prepared/{train,validation}.parquet`;
`test_inputs.parquet` contains no numeric targets. [Preparation and limits](docs/MegaScale_Expansion_v1.md).

64 Tsuboyama2023 assays /117,811variants reuse the five cached files
`data/raw/protein_multitask_v1/parts/train-0000{0,1,2,3,4}-of-00005.parquet`.
Exact direct URLs, SHA-256, bytes and paths: [source manifest](configs/data/protein_stability_v1.json).
Original deposited data CC-BY-4.0; ProteinGym processed distribution MIT;
[attribution and transformations](LICENSES/Protein_Stability_v1.md).
[Grouped split, trained pilot and validation limits](docs/Protein_Stability_Pilot_v1.md).
No additional download or automatic publication. Not the complete MegaScale dataset.

## Carbon training corpora

Explicit TRAIN-only index: `configs/data/carbon_training_sources_v1.json`.
Use `minimol-data --manifest configs/data/carbon_training_sources_v1.json list --available`.

- `carbon_a.fungi_train`: `data/raw/carbon_training_pilot_v1/carbon_a_fungi.parquet` —3176annotated98kb windows from the publisher Apache-2.0 training release.
- `carbon_x.finedna_sequence_analysis`: `data/raw/carbon_training_pilot_v1/finedna_sequence_analysis.parquet` —7561SFT conversations at pinned FineDNA revision. Publisher Apache-2.0; original third-party mid-training terms remain in effect.

[Direct URLs, usage and prepared exports](docs/Carbon_Training_Data_v1.md) · [Recorded terms](LICENSES/Carbon_Training_Data_v1.md). These are actual downloaded TRAIN files, not new independent test cohorts.
