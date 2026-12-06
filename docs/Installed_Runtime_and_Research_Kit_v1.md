# Installed inference and local research kit

`minimol.runtime` and `minimol-predict` load the five current Solv/GB1/BBB
configurations from a model directory with an installed wheel. They verify
numerical source pins against **installed package files**,not workspace/src.
Frozen trained backends/weights were not edited. Payload hashes,parameter counts,
normalization,assay/input scope and invalid behavior are checked.

```python
from minimol.runtime import load_bundle
model = load_bundle("models/solv-single")
model.predict([{"smiles": "CCO"}])
```

```bash
minimol-predict models/gb1-single --input examples/gb1.json
```

GB1 inputs require its exact assay and four sites/full matching reference.
Molecule inputs retain fallback/rejection behavior from their model cards.
Only these reviewed schemas are supported;this is not arbitrary model loading.

## What was actually verified

`scripts/check_installed_workflow.py` builds a separate venv,installs the wheel
without an editable checkout and verifies imports come from that installation.
The original checkout/data/config/artifact reads are blocked during child runs.
Five console-CLI predictions match native outputs on64validation examples per
configuration,plus molecule-invalid/size cases. Existing full-validation native
CPU/GPU replay reports remain separate evidence.

In a separate workspace it replays actual BigSol source verification,preparation,
one Ridge fit and prediction from copied verified raw files. Holdout file access
is blocked during train/predict. The same negative validation score is reproduced.
Three code-verification snapshots come from installed wheel files,not an original
checkout. The network source download was verified earlier,not repeated here.

**Dependencies are reused from the existing Python environment.** This does not
test fresh network dependency resolution,all OS/Python combinations or binary
dependency compatibility. Versions and exact wheel checksum are recorded.
The wheel contains code/licenses,not trained weights or raw measurement tables.
`requests` is now declared;chemistry inference requires the`chem`extra/RDKit.

Evidence:`artifacts/install_check_v3/report.json`. The earlier dependency-path
check failure was corrected by explicitly sharing all dependency directories;
it was not a model-quality failure or a hidden fresh-resolver success.

## Concrete local release candidate

`release.kit.build/verify` creates a `.tar.gz` containing the verified runtime
wheel,five licensed inference configurations,source/model cards,examples and
installation evidence. Archive file hashes are checked against the directory,
model tensors are loaded through the installed-runtime API,and Apache-2.0/source
notices are retained. The archive excludes raw data,TRAIN/VAL tables,optimizer
states and control pickle. Source model tensor bytes are unchanged.

Solv andGB1 remain scoped consumed-archive gains. BBB gain is unconfirmed.
The kit is local,not uploaded or claimed as an independent-study/SOTA release.
Generic research Hub catalog/config workflows still use a research workspace;
this check proves the specific BigSol workflow and reviewed inference schemas,
not every historical tool on a source-free installation.
