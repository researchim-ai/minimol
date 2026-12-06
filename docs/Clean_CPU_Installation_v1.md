# Clean CPU installation and CYP reproduction

The actual clean-install receipt is `artifacts/clean_runtime_v1/report.json`:
PASS_FRESH_RESOLVED_CPU_INSTALL_AND_15_CLI_PROFILES. Thirty-five dependency
packages were resolved/downloaded into a new environment without shared site
packages, including PyTorch 2.7.0+cpu. Installation took about 125 seconds here;
the environment occupies approximately 1.52 GB. Small model files do not mean a
small PyTorch/RDKit environment. This verifies Linux x86_64 / Python 3.12 CPU,
not a supported-platform matrix or a universally reproducible install duration.

All nine existing kit profiles and all six new CYP ensemble CLI endpoints matched
original predictions exactly. CYP single and ensemble Python APIs also matched.
Original checkout/data access was blocked by an audit hook. RDKit resources were
verified inside the fresh environment; inherited RDBASE was removed to prevent
host-resource leakage. Dependencies were genuinely installed, not reused through
shared site paths. `scripts/check_clean_runtime_v1.py` records the procedure.

The staging directory `artifacts/release_staging_v1/final_v2` separates:

- `minimol-source-v1.tar.gz`: Git-free code/config/docs/tests, no raw data or weights.
- `minimol-cyp-data-v1.tar.gz`: attributed six-endpoint CC-BY data, rights snapshots,
  consumed public-test inputs/labels and fixed predictions for metric reproduction.
- Existing trained weights remain in their separate Apache-2.0 CYP bundle;
  the original nine-profile kit remains a separate asset.

After unpacking source and data into sibling `source` and `cyp-data` directories:

```bash
cd source
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-cpu-lock.txt
.venv/bin/python -m pip install --no-deps .
.venv/bin/python scripts/restore_cyp_data_v1.py ../cyp-data --workspace .
.venv/bin/python scripts/reproduce_cyp_metrics_v1.py ../cyp-data
```

Fresh CPU training from this source checkout (keep the data cache path exact):

```bash
PYTHONPATH=src .venv/bin/python -m minimol.research_cyp_data configs/research/cyp_data_v1.json --out artifacts/cyp_canonical_v1/data
PYTHONPATH=src .venv/bin/python -m minimol.research_cyp_train configs/research/cyp_training_v1.json --endpoint cyp3a4_substrate_carbonmangels --device cpu --out artifacts/cyp_reproduction/training
```

Research orchestration resolves workspace-relative pinned files from the source
checkout; use PYTHONPATH=src as shown. Installed inference has its own portable
bundle contract. Output directories must be new; do not overwrite old runs.

The clean lock contains exact versions derived from the actual successful pip
resolution, without local wheel URIs. It is not a hash-pinned wheelhouse. Online
package availability is still required. Source dependencies and data licenses
remain separate. No credentials or external service accounts are needed.

Fresh training is available through the typed operations `cyp.data.prepare` and
`cyp.train` with `configs/research/cyp_data_v1.json` and `cyp_training_v1.json`.
The protocol pins source code and input manifests; preserve paths and content
when reproducing. The verified clean-copy run restored all six datasets, reproduced
the preparation manifest exactly, and performed all three fresh CYP3A4-substrate
CPU fits while blocking every open of test_reference.csv. See
`artifacts/clean_runtime_v1/research_replay.json`. It does not assert CPU/GPU
training bitwise equivalence or reopen test labels to score the replayed weights.

For inference, provide the separately unpacked six-endpoint weight bundle:

```bash
minimol-cyp /path/to/bundle --input molecule.json --out predictions.json
```

`molecule.json` contains exactly `endpoint` and `smiles`, for example
`{"endpoint":"cyp3a4_veith","smiles":["CCO"]}`. Default is fixed-three ensemble;
`--single` uses seed11. Invalid/empty SMILES return a marked TRAIN-prior fallback,
not an unflagged neural prediction. Do not interpret outputs as calibrated
clinical risk, a diagnosis or evidence that a molecule is experimentally active.

The full six-endpoint public metric/2,000-draw interval replay also passed in the
fresh CPU environment: `artifacts/clean_runtime_v1/public_metric_replay.json`.
This reproduces fixed evidence; it does not add independent quality evidence.
