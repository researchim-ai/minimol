"""Same-GPU short-window controls and native1,024bp Minimol comparison."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from benchmark_carbon_cds_v1 import sha, write
from benchmark_carbon_long_context_v1 import checked


def run(long_root, model_path, out):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from minimol.research_cds_reference import probability, runtime

    root, p = checked(long_root)
    short = Path(p["short_root"])
    sp = json.loads((short / "protocol.json").read_text())
    if sha(sp["source"]) != sp["source_sha256"]:
        raise ValueError("original evaluation inputs changed")
    if not torch.cuda.is_available():
        raise ValueError("host GPU context required")
    rows = np.load(short / "inputs.npz", allow_pickle=False)["row_indices"]
    with np.load(sp["source"], allow_pickle=False) as d:
        codes = d["codes"][rows]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(11)
    tick = time.monotonic()
    predictions = {}
    for width in [1020, 1024]:
        members = []
        for seed in [11, 29, 47]:
            m, _ = runtime(Path("artifacts/cds_reference_v1") / f"seed{seed}")
            m.to("cuda")
            members.append(probability(m, codes[:, :width], "cuda")[:, :, :1020])
            del m
        predictions[f"minimol_{width}"] = np.mean(members, axis=0)
    old_inventory = json.loads((root / "carbon_a/model_inventory.json").read_text())
    if any(sha(Path(model_path) / k) != v for k, v in old_inventory.items()):
        raise ValueError("Carbon-A code/weights changed")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    m = (
        AutoModelForTokenClassification.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    values = []
    for row in codes[:, :1020]:
        text = "".join("ACGT"[int(c)] for c in row)
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        if ids.shape != (1, 170):
            raise ValueError("exact short tokens required")
        with torch.inference_mode():
            logits = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            values.append(logits.float().softmax(-1)[0, :, 1].reshape(2, 1020).cpu().numpy())
    predictions["carbon_a_1020"] = np.asarray(values)
    np.savez_compressed(out / "predictions.npz", **predictions)
    write(
        out / "prediction-receipt.json",
        dict(
            predictions_sha256=sha(out / "predictions.npz"),
            long_protocol_sha256=sha(root / "protocol.json"),
            runner_sha256=sha(__file__),
            wall_seconds=time.monotonic() - tick,
            device=torch.cuda.get_device_name(),
            labels_decoded=False,
            scope="Post-assessment diagnostic; no fitting or new quality confirmation",
        ),
    )


def assess(long_root, out):
    from sklearn.metrics import f1_score

    root, p = checked(long_root)
    short = Path(p["short_root"])
    out = Path(out)
    r = json.loads((out / "prediction-receipt.json").read_text())
    if (
        r["predictions_sha256"] != sha(out / "predictions.npz")
        or r["long_protocol_sha256"] != sha(root / "protocol.json")
        or r["runner_sha256"] != sha(__file__)
    ):
        raise ValueError("control inputs/code/predictions changed")
    sp = json.loads((short / "protocol.json").read_text())
    if sha(sp["source"]) != sp["source_sha256"]:
        raise ValueError("reference changed")
    rows = np.load(short / "inputs.npz", allow_pickle=False)["row_indices"]
    values = dict(np.load(out / "predictions.npz", allow_pickle=False))
    with np.load(sp["source"], allow_pickle=False) as d:
        y, mask = d["labels"][rows, :, :1020], d["mask"][rows, :1020]
    mask[:, -129:] = False
    valid = np.broadcast_to(mask[:, None, :], y.shape)
    scores = {}
    for name, v in values.items():
        cpu_name = "minimol" if name.startswith("minimol") else "carbon_a"
        cpu = np.load(short / cpu_name / "predictions.npz", allow_pickle=False)["predictions"]
        scores[name] = dict(
            native_base_f1=float(f1_score(y[valid], v[valid] >= 0.5, zero_division=0)),
            native_base_brier=float(np.mean((v[valid] - y[valid]) ** 2)),
            mean_abs_change_from_cpu_1020=float(np.abs(v - cpu).mean()),
        )
    write(
        out / "assessment.json",
        dict(
            scores=scores,
            recommended_comparison="Minimol native1,024bp vs Carbon-A98,304bp on same762interior bases perstrand/window",
            exploratory_only="Minimol fed98,304bp exceeds its public1,024bp contract; do not treat as supported native inference",
            independent_quality=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "assess"])
    p.add_argument("--long-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model")
    a = p.parse_args()
    if a.action == "run":
        run(a.long_root, a.model, a.out)
    else:
        assess(a.long_root, a.out)
