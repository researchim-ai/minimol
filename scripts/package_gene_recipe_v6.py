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
    code = Path("src/minimol/gene_context_model.py").read_text()
    old_import = "from minimol.gene_warmup_model import GeneWarmup"
    if code.count(old_import) != 1:
        raise ValueError("unexpected model import")
    (out / "model.py").write_text(
        code.replace(old_import, "from gene_warmup_model import GeneWarmup")
    )
    shutil.copyfile("src/minimol/gene_warmup_model.py", out / "gene_warmup_model.py")
    shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    shutil.copyfile("LICENSES/Carbon_Training_Data_v1.md", out / "SOURCE_NOTICE.md")
    sys.path.insert(0, str(out.resolve()))
    spec = importlib.util.spec_from_file_location("multicohort_packaged", out / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original, copied = GeneContext().eval(), module.GeneContext().eval()
    original.load_state_dict(state)
    copied.load_state_dict(recovered)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    codes = torch.randint(0, 5, (1, 16384))
    with torch.inference_mode():
        a, b = original(codes), copied(codes)
    if not torch.equal(a, b) or not torch.isfinite(b).all():
        raise ValueError("standalone CPU replay mismatch")
    c, m = r["selected"]["coccidioides"], r["selected"]["mycena"]
    (out / "MODEL_CARD.md").write_text(f"""# Minimol Gene Recipe v6 — {r["arm"]} research checkpoint

Own **{r["parameters"]:,} parameters**, Apache-2.0 weights. Same GeneContext
architecture; continued on3584TRAIN windows across9fungal genera. No Carbon
weights or distillation; Mycena/Coccidioides are validation only.

Primary native16kb development F1: Coccidioides **{c["macro_f1"]:.6f}**,
Mycena **{m["macro_f1"]:.6f}**; macro over genera **{r["selected_macro_genus_f1"]:.6f}**.
Primary mean Brier **{r["selected_macro_genus_brier"]:.6f}**, from
**{r["initial_macro_genus_brier"]:.6f}** in the starting v5-last checkpoint.
Mycena native Brier **{m["macro_brier"]:.6f}**. This recipe is selected for proper
score with per-genus F1 floors, not universally highest F1.
Native Carbon-A98kb reference F1 is0.990363/0.981103 on the respective development
cores, with different pretraining exposure. **Carbon-A is not beaten.**

Secondary32kb RC averaging (two forward passes, same weights): Coccidioides F1
**{r["secondary"]["coccidioides"]["rc_average32"]["macro_f1"]:.6f}**, Mycena F1
**{r["secondary"]["mycena"]["rc_average32"]["macro_f1"]:.6f}**.
Single seed, reused development, correlated windows from limited assemblies;
no independent test or full-gene accuracy claim. Pseudomassariella assessment
remains unopened. This is not a broadly validated gene finder.

Checkpoint selected at update{r["best_step"]} by minimum mean16kb Brier, with
each genus no worse Brier and F1 at least its starting value minus0.01.
Last weights are separately preserved. Physical batches64x16kb/32x32kb,
BF16 base and FP32 GRU, no gradient accumulation. Dice coefficient{r["dice_weight"]}.
See docs/Gene_Diagnosis_and_Recipe_v6.md for matched-arm comparison and limits.

Input integer codes A0/C1/G2/T3/N4, shape[batch,16384] or[batch,32768]. Output
logits[batch,2,length], plus strand then minus. Scores are not calibrated.
Scoring excludes N and256bases at each target-core edge. No phase/state decoder;
98kb accuracy is unverified. Dependencies: torch and safetensors.

```python
import torch
from model import GeneContext
from safetensors.torch import load_file

model = GeneContext().eval()
model.load_state_dict(load_file("model.safetensors"))
codes = torch.zeros((1, 32768), dtype=torch.long)  # replace with encoded DNA
with torch.inference_mode():
    scores = model(codes).sigmoid()
    reverse = torch.tensor([3, 2, 1, 0, 4], device=codes.device)[codes.flip(-1)]
    rc_scores = model(reverse).sigmoid().flip((1, 2))
    averaged = (scores + rc_scores) / 2  # optional, two passes
```

Only own source/weights/notices are bundled. Safetensors tensors and standalone
CPU FP32 replay match exactly; this is not CPU/CUDA-BF16 equality or a quality test.
""")
    write(
        out / "manifest.json",
        dict(
            schema="minimol_gene_recipe_bundle_v6",
            parameters=r["parameters"],
            arm=r["arm"],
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
    parser.add_argument("--config", default="configs/research/gene_recipe_bce_v6.json")
    parser.add_argument("--run", default="artifacts/gene_diagnosis_v6/bce")
    parser.add_argument("--out", default="artifacts/gene_diagnosis_v6/bce/bundle")
    args = parser.parse_args()
    package(args.config, args.run, args.out)
