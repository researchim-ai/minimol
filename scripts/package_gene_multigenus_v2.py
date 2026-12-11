"""Export only own inference tensors/code and recorded source notices."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_warmup_model import GeneWarmup


def package(run, out):
    run, out = Path(run), Path(out)
    report = json.loads((run / "report.json").read_text())
    if sha(run / "best.pt") != report["model_sha256"]:
        raise ValueError("checkpoint identity mismatch")
    config = json.loads(Path("configs/research/gene_multigenus_v2.json").read_text())
    if (
        sha("src/minimol/gene_warmup_model.py")
        != config["code_sha256"]["src/minimol/gene_warmup_model.py"]
    ):
        raise ValueError("model source changed")
    out.mkdir(parents=True, exist_ok=False)
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    save_file(state, str(out / "model.safetensors"))
    recovered = load_file(str(out / "model.safetensors"))
    if state.keys() != recovered.keys() or any(
        not torch.equal(state[k], recovered[k]) for k in state
    ):
        raise ValueError("tensor export mismatch")
    model = GeneWarmup().eval()
    model.load_state_dict(recovered)
    torch.set_num_threads(2)
    with torch.inference_mode():
        output = model(torch.zeros((1, 16384), dtype=torch.long))
    if output.shape != (1, 2, 16384) or not torch.isfinite(output).all():
        raise ValueError("CPU inference smoke failed")
    shutil.copyfile("src/minimol/gene_warmup_model.py", out / "model.py")
    shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    shutil.copyfile("LICENSES/Carbon_Training_Data_v1.md", out / "SOURCE_NOTICE.md")
    f1 = report["validation"]["macro_f1"]
    brier = report["validation"]["macro_brier"]
    (
        out / "MODEL_CARD.md"
    ).write_text(f"""# Minimol Gene Multigenus v2 — research binary-CDS checkpoint

Own 3,497,170-parameter architecture and weights, Apache-2.0. No Carbon weights,
teacher predictions or learned decoder are included. Continuation from Gene Warmup v1.

Development F1 **{f1:.6f}**, Brier **{brier:.6f}** on the unchanged 32 Coccidioides
windows (threshold 0.5, unknown-base and 256bp edge masks). Native Carbon-A F1
0.990363 on the same cores, with different pretraining exposure and 98kb input.
No independent-test, full-gene or superiority claim. Correlated windows, not genomes.

TRAIN: 512 windows each of Histoplasma, Fonsecaea and Knufia; genus/prefix separated
from development. All sources were publisher TRAIN for Carbon-A. Mixed 16/32kb
continuation jointly changes diversity and context, so it is not a causal ablation.
The selected checkpoint is chosen on 16kb validation, including the parent as fallback.
See docs/Gene_Multigenus_v2.md in the source repository and SOURCE_NOTICE.md.

Input: integer base codes A=0,C=1,G=2,T=3,N=4, shape [batch,16384]. Training also
uses 32768bp; its separate context evaluation is in the run report. Do not infer
98kb accuracy from the underlying architecture accepting that shape.
Output logits: [batch,2,length], plus strand then minus strand. Sigmoid scores
are not calibrated probabilities. No gene boundaries, exon phases or transcript decoder.

```python
import torch
from safetensors.torch import load_file
from model import GeneWarmup

model = GeneWarmup().eval()
model.load_state_dict(load_file("model.safetensors"))
# Replace with encoded uppercase DNA of exactly 16384 bases.
codes = torch.zeros((1, 16384), dtype=torch.long)
with torch.inference_mode():
    scores = model(codes).sigmoid()
```

Dependencies: torch and safetensors. No remote code download, optimizer or raw data
is needed for inference. CPU smoke is a loading/shape check; it is not a second
quality evaluation or exact CPU/BF16 parity guarantee.
""")
    write(
        out / "manifest.json",
        dict(
            schema="minimol_gene_inference_bundle_v2",
            parameters=report["parameters"],
            run_report_sha256=sha(run / "report.json"),
            checkpoint_sha256=report["model_sha256"],
            inference_tensor_export_exact=True,
            cpu_smoke_shape=list(output.shape),
            validation=report["validation"],
            validation_32k=report["validation_32k"],
            independent_test=False,
            files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    package(args.run, args.out)
