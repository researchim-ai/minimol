"""Export the selected two-cohort checkpoint with standalone source and actual model card."""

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
from minimol.gene_capacity_model import GeneCapacity
from minimol.gene_context_model import GeneContext


def package(config, run, out):
    run, out = Path(run), Path(out)
    p = json.loads(Path(config).read_text())
    r = json.loads((run / "report.json").read_text())
    if r["config_sha256"] != sha(config) or r["best_sha256"] != sha(run / "best.pt"):
        raise ValueError("frozen run identity mismatch")
    for path, digest in p["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("executed source changed")
    out.mkdir(parents=True, exist_ok=False)
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    save_file(state, str(out / "model.safetensors"))
    recovered = load_file(str(out / "model.safetensors"))
    if state.keys() != recovered.keys() or any(
        not torch.equal(state[k], recovered[k]) for k in state
    ):
        raise ValueError("export tensor mismatch")
    expanded = p["model_variant"] == "expanded"
    code = Path("src/minimol/gene_context_model.py").read_text()
    old_import = "from minimol.gene_warmup_model import GeneWarmup"
    if code.count(old_import) != 1:
        raise ValueError("unexpected model import")
    (out / "model.py").write_text(
        code.replace(old_import, "from gene_warmup_model import GeneWarmup")
    )
    if expanded:
        (out / "gene_context_model.py").write_text((out / "model.py").read_text())
        code = Path("src/minimol/gene_capacity_model.py").read_text()
        (out / "model.py").write_text(
            code.replace(
                "from minimol.gene_context_model import GeneContext",
                "from gene_context_model import GeneContext",
            )
        )
    shutil.copyfile("src/minimol/gene_warmup_model.py", out / "gene_warmup_model.py")
    shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    shutil.copyfile("LICENSES/Carbon_Training_Data_v1.md", out / "SOURCE_NOTICE.md")
    sys.path.insert(0, str(out.resolve()))
    spec = importlib.util.spec_from_file_location("multicohort_packaged", out / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = (GeneCapacity() if expanded else GeneContext()).eval()
    copied = (module.GeneCapacity() if expanded else module.GeneContext()).eval()
    original.load_state_dict(state)
    copied.load_state_dict(recovered)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    codes = torch.randint(0, 5, (1, 16384))
    with torch.inference_mode():
        a, b = original(codes), copied(codes)
    if not torch.equal(a, b) or not torch.isfinite(b).all():
        raise ValueError("standalone CPU replay mismatch")
    shutil.copyfile("LICENSES/Basidio_Training_v7.md", out / "BASIDIO_SOURCE_NOTICE.md")
    data = json.loads((Path(p["train_data"]) / "report.json").read_text())
    c, m = r["selected"]["coccidioides"], r["selected"]["mycena"]
    model_class = "GeneCapacity" if expanded else "GeneContext"
    (out / "MODEL_CARD.md").write_text(f"""# Minimol Gene data/capacity v7 — {r["arm"]}

Own **{r["parameters"]:,} parameters**, Apache-2.0 weights. Binary strand-specific
CDS occupancy, not a complete gene finder. No Carbon weights or distillation.
Training dataset: {data["train_rows"]} 98kb windows; {data["train_genera"]} terminal
taxonomic groups. Crops16/32kb, balanced lengths, RC augmentation. Same v6 BCE
parent and 300-update budget across the three v7 arms, one seed109 on GPU0.
Expanded model adds four FFN branches; initial predictions match compact exactly.

Selected native16kb development: Coccidioides F1 **{c["macro_f1"]:.6f}**,
Brier **{c["macro_brier"]:.6f}**; Mycena F1 **{m["macro_f1"]:.6f}**,
Brier **{m["macro_brier"]:.6f}**. Mean Brier **{r["selected_macro_genus_brier"]:.6f}**.
Selected at update{r["best_step"]} by lowest mean Brier with each-cohort Brier
no worse than parent and F1>=parent-0.01. Last weights retained separately.
Secondary32kb RC averaging (two passes): Coccidioides F1
**{r["secondary"]["coccidioides"]["rc_average32"]["macro_f1"]:.6f}**,
Mycena **{r["secondary"]["mycena"]["rc_average32"]["macro_f1"]:.6f}**.

Carbon-A native98kb reference F1 is0.990363/0.981103 on the same cores, with
unequal pretraining exposure/context. **Carbon-A is not beaten.** These cores
originate in its publisher TRAIN. Reused development; no independent test,
assembly/homology independence or broad generalization claim. Mycena and
Coccidioides excluded from gradients. Reserved Pseudomassariella/Desarmillaria
labels unopened. Windows are correlated; taxonomic groups are not independent
assemblies. 300 updates is not convergence; same update budget is not same epoch
coverage or FLOPs across model sizes.

Expanded TRAIN includes Agaricus/Fibroporia, Postia and Psilocybe rows selected
from mixed shards by metadata. Signed integer labels in[-2,-1,0,1,2] mapped via
raw!=0 after gene_ratio checks. All786selected nonunit occurrences (393unique
strand positions) verified inside original Agaricus CDS. This is not a full
reference audit for every TRAIN label; magnitude2's original cause is unknown.
Original strict adapter and previous runs unchanged. See
`docs/Gene_Basidio_Data_and_Capacity_v7.md` and the acquisition/data receipts.

Input codes A0/C1/G2/T3/N4, shape[batch,16384] or[batch,32768]; output
logits[batch,2,length], plus then minus. Uncalibrated scores; scoring masks N and
256bp target edges. No phase/state decoder, full-gene or98kb accuracy claim.
Dependencies torch/safetensors. Standalone CPU FP32 replay and exported tensors
match exactly; CUDA-BF16 equality is not claimed.

```python
import torch
from model import {model_class}
from safetensors.torch import load_file
model = {model_class}().eval()
model.load_state_dict(load_file("model.safetensors"))
codes = torch.zeros((1, 16384), dtype=torch.long)  # replace with encoded DNA
with torch.inference_mode():
    scores = model(codes).sigmoid()
```
""")
    write(
        out / "manifest.json",
        dict(
            schema="minimol_gene_data_capacity_bundle_v7",
            parameters=r["parameters"],
            arm=r["arm"],
            model_variant=p["model_variant"],
            train_rows=data["train_rows"],
            dice_weight=r["dice_weight"],
            tensor_export_exact=True,
            standalone_cpu_replay_max_abs_error=float((a - b).abs().max()),
            config_sha256=sha(config),
            report_sha256=sha(run / "report.json"),
            selected=r["selected"],
            secondary=r["secondary"],
            independent_test=False,
            files={f.name: sha(f) for f in out.iterdir() if f.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/research/gene_capacity_compact_basidio_v7.json"
    )
    parser.add_argument("--run", default="artifacts/gene_basidio_v7/compact_basidio")
    parser.add_argument("--out", default="artifacts/gene_basidio_v7/compact_basidio/bundle")
    args = parser.parse_args()
    package(args.config, args.run, args.out)
