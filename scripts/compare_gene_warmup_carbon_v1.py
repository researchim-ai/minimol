"""Frozen Carbon-A native-context reference on the compact pilot's development cores."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from train_gene_warmup_v1 import metrics
from transformers import AutoModelForTokenClassification, AutoTokenizer

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def run(data, out, compact_run):
    data, out = Path(data), Path(out)
    report = json.loads((data / "report.json").read_text())
    for name, digest in report["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared development data changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise ValueError("admitted host GPU required")
    out.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    model_path = Path("/home/user/workspace/models/Carbon-A-1.2B")
    if (
        sha(model_path / "model.safetensors")
        != "5e0a58184ac94be5c729b3d94464bb5fd400340c6ab4d2c63f4a3b97a850f71c"
    ):
        raise ValueError("reference weights changed")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    model = (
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
    codes = np.load(data / "validation_codes.npy", mmap_mode="r")
    labels = np.load(data / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((data / "validation_offsets.json").read_text())
    values = []
    oov = 0
    for i, offset in enumerate(offsets):
        if time.monotonic() - tick > 160:
            raise TimeoutError("reference160second budget")
        text = "".join("ACGTN"[int(v)] for v in codes[i])
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        if ids.shape != (1, 16384):
            raise ValueError("native six-mer coverage required")
        oov += int((ids < 32).sum())
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            if logits.shape != (1, 196608, 2):
                raise ValueError("native strand/base layout")
            prob = (
                logits.reshape(1, 2, 98304, 2)[:, :, offset : offset + 16384]
                .float()
                .softmax(-1)[0, :, :, 1]
            )
            values.append(prob.cpu().numpy())
        write(out / f"progress-{i + 1}.json", dict(rows=i + 1, seconds=time.monotonic() - tick))
    values = np.asarray(values)
    np.savez_compressed(out / "predictions.npz", probabilities=values)
    carbon_parameters = sum(v.numel() for v in model.parameters())
    carbon_peak = torch.cuda.max_memory_allocated()
    del model
    torch.cuda.empty_cache()
    from minimol.gene_warmup_model import GeneWarmup

    compact_run = Path(compact_run)
    cr = json.loads((compact_run / "report.json").read_text())
    if sha(compact_run / "best.pt") != cr["model_sha256"]:
        raise ValueError("frozen compact checkpoint changed")
    compact = GeneWarmup().cuda().eval()
    compact.load_state_dict(
        torch.load(compact_run / "best.pt", map_location="cpu", weights_only=True)
    )
    full = []
    for i, offset in enumerate(offsets):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.tensor(np.array(codes[i : i + 1]), device="cuda", dtype=torch.long)
            score = compact(x).float().sigmoid()[0, :, offset : offset + 16384]
            full.append(score.cpu().numpy())
    full = np.asarray(full)
    np.savez_compressed(out / "compact_full_context.npz", probabilities=full)
    write(
        out / "report.json",
        dict(
            status="COMPLETE_NATIVE_CARBON_A_DEVELOPMENT_REFERENCE",
            scores=metrics(values, labels, codes, offsets),
            seconds=time.monotonic() - tick,
            native_context_bp=98304,
            scored_context_bp=16384,
            rows=len(offsets),
            unknown_sixmer_tokens=oov,
            parameters=carbon_parameters,
            device=torch.cuda.get_device_name(),
            peak_allocated_bytes=carbon_peak,
            compact_primary_16kb_scores=cr["validation"],
            compact_secondary_98kb_scores=metrics(full, labels, codes, offsets),
            compact_secondary_checkpoint_sha256=cr["model_sha256"],
            compact_secondary_scope="same fixed checkpoint,context extension diagnostic only; not used for checkpoint selection",
            data_report_sha256=sha(data / "report.json"),
            predictions_sha256=sha(out / "predictions.npz"),
            runner_sha256=sha(__file__),
            independent_test=False,
            training_exposure="This validation source is part of publisher TRAIN for Carbon-A",
            scope="Development comparison on same masked biological cores; Carbon-A native98kb versus compact16kb, training exposure differs; no gene-level or independent superiority",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--compact-run", required=True)
    a = p.parse_args()
    run(a.data, a.out, a.compact_run)
