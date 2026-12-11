"""Package one verified own checkpoint with standalone source and exact CPU replay."""

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext
from minimol.gene_warmup_model import GeneWarmup


def package(config, run, out, assessment_file):
    run, out = Path(run), Path(out)
    p = json.loads(Path(config).read_text())
    data_report = json.loads((Path(p["data"]) / "report.json").read_text())
    r = json.loads((run / "report.json").read_text())
    if r["config_sha256"] != sha(config) or r["model_sha256"] != sha(run / "best.pt"):
        raise ValueError("run/config/model changed")
    for path, digest in p["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("executed source changed")
    out.mkdir(parents=True, exist_ok=False)
    recurrent = r["variant"] == "recurrent"
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    save_file(state, str(out / "model.safetensors"))
    exported = load_file(str(out / "model.safetensors"))
    if state.keys() != exported.keys() or any(
        not torch.equal(state[k], exported[k]) for k in state
    ):
        raise ValueError("export tensor mismatch")
    source = Path(
        "src/minimol/gene_context_model.py" if recurrent else "src/minimol/gene_warmup_model.py"
    )
    code = source.read_text()
    if recurrent:
        old_import = "from minimol.gene_warmup_model import GeneWarmup"
        if code.count(old_import) != 1:
            raise ValueError("unexpected model dependency import")
        code = code.replace(old_import, "from gene_warmup_model import GeneWarmup")
        shutil.copyfile("src/minimol/gene_warmup_model.py", out / "gene_warmup_model.py")
    (out / "model.py").write_text(code)
    sys.path.insert(0, str(out.resolve()))
    spec = importlib.util.spec_from_file_location("own_gene_context_packaged", out / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = (GeneContext() if recurrent else GeneWarmup()).eval()
    packaged = (module.GeneContext() if recurrent else module.GeneWarmup()).eval()
    model.load_state_dict(state)
    packaged.load_state_dict(exported)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    inputs = torch.randint(0, 5, (1, 16384))
    with torch.inference_mode():
        a, b = model(inputs), packaged(inputs)
    if a.shape != (1, 2, 16384) or not torch.isfinite(b).all() or not torch.equal(a, b):
        raise ValueError("standalone source CPU prediction mismatch")
    shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    shutil.copyfile("LICENSES/Carbon_Training_Data_v1.md", out / "SOURCE_NOTICE.md")
    model_class = "GeneContext" if recurrent else "GeneWarmup"
    assessment_path = Path(assessment_file)
    assessment = json.loads(assessment_path.read_text())
    if assessment["run_report_sha256"][r["variant"]] != sha(run / "report.json"):
        raise ValueError("secondary assessment belongs to different checkpoint")
    secondary = assessment["results"][r["variant"]]
    (
        out / "MODEL_CARD.md"
    ).write_text(f"""# Minimol compact gene model — {r["variant"]} research checkpoint

Own architecture/weights, Apache-2.0. **{r["parameters"]:,} parameters**.
No Carbon weights, teacher targets, optimizer or raw data are bundled.
Continuation from the checkpoint pinned in the training recipe; not a new from-scratch fit.

Development base-level F1 {r["validation"]["macro_f1"]:.6f}, Brier
{r["validation"]["macro_brier"]:.6f} with 16kb input; F1
{r["validation_32k"]["macro_f1"]:.6f} with 32kb input on the same16kb targets.
Native Carbon-A98kb reference F1 0.990363 on those targets, with different training
exposure. These are reused 32 Coccidioides development windows, not independent test.
TRAIN: {data_report["train_rows"]} selected windows across {data_report["train_genera"]} fungal genera. All source shards were
publisher TRAIN for Carbon-A. No full-gene, universal biology or superiority claim.

Secondary fixed reverse-complement probability averaging gives F1
{secondary["16384"]["rc_average"]["macro_f1"]:.6f} at16kb and
{secondary["32768"]["rc_average"]["macro_f1"]:.6f} at32kb on those development cores.
It uses the same weights and two forward passes; it did not select the checkpoint.
Scoring excludes N and256bases at each target-core edge.

See docs/Gene_Context_v3.md in the repository for the fixed paired recipe,
resource admission, selection criterion, limitations and source citations.
Broader TRAIN continuation is documented separately in docs/Gene_Expansion_v4.md.
The checkpoint is selected by 16kb validation F1 including the parent as fallback;
32kb evaluation is secondary. Both strands output binary-CDS logits, not gene phases.

Input integer codes A0/C1/G2/T3/N4, shape [batch,16384] or [batch,32768].
Output logits [batch,2,length], plus then minus strand. Sigmoid scores are not
calibrated. 98kb quality is unverified. Dependencies: torch, safetensors.
The standalone source only rewrites the package import to a local bundled file.

```python
import torch
from safetensors.torch import load_file
from model import {model_class}

model = {model_class}().eval()
model.load_state_dict(load_file("model.safetensors"))
codes = torch.zeros((1, 16384), dtype=torch.long)  # replace with encoded DNA
with torch.inference_mode():
    scores = model(codes).sigmoid()
    # Optional secondary RC averaging: two passes, same weights.
    reverse = torch.tensor([3, 2, 1, 0, 4], device=codes.device)[codes.flip(-1)]
    scores_rc = model(reverse).sigmoid().flip((1, 2))
    scores_averaged = (scores + scores_rc) / 2
```

Safetensors export is bitwise exact; standalone bundled code reproduces CPU FP32
predictions exactly on a fixed random input. This is not a second quality test
or a promise of exact CPU/CUDA-BF16 equality.
""")
    write(
        out / "manifest.json",
        dict(
            schema="minimol_gene_context_bundle_v3",
            variant=r["variant"],
            parameters=r["parameters"],
            tensor_export_exact=True,
            standalone_cpu_replay_max_abs_error=float((a - b).abs().max()),
            run_report_sha256=sha(run / "report.json"),
            config_sha256=sha(config),
            validation=r["validation"],
            validation_32k=r["validation_32k"],
            secondary_rc_averaged=secondary,
            independent_test=False,
            files={path.name: sha(path) for path in out.iterdir() if path.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--assessment", default="artifacts/gene_context_v3/assessment/report.json")
    args = parser.parse_args()
    package(args.config, args.run, args.out, args.assessment)
