"""TRAIN-only fixed-nine-crop memorization probe, not generalization or model selection."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from train_gene_context_v3 import cuda_batch
from train_gene_warmup_v1 import metrics, predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext
from minimol.gene_objectives import binary_cds_loss


def run(out):
    root = Path("artifacts/gene_expansion_v4/data2")
    dr = json.loads((root / "report.json").read_text())
    for name, digest in dr["files"].items():
        if sha(root / name) != digest:
            raise ValueError("frozen TRAIN changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 5 * 1024**3:
        raise ValueError("5GiB free host GPU required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((root / "train_rows.json").read_text())
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["taxaonomy"][-1], []).append(i)
    indices = [
        min(
            groups[g],
            key=lambda i: hashlib.sha256(json.dumps(rows[i], sort_keys=True).encode()).digest(),
        )
        for g in sorted(groups)
    ]
    write(
        out / "selection.json",
        dict(
            indices=indices,
            genera=sorted(groups),
            offset=40960,
            selection="one metadata-hash-selected TRAIN crop per genus before decoding targets",
            fitting=True,
            independent_test=False,
            validation_labels_read=False,
        ),
    )
    c = np.array(np.load(root / "train_codes.npy", mmap_mode="r")[indices])
    y = np.array(np.load(root / "train_labels.npy", mmap_mode="r")[indices])
    offsets = [40960] * len(indices)
    torch.set_num_threads(2)
    torch.manual_seed(83)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = GeneContext().cuda()
    parent = Path("artifacts/gene_multicohort_v5/last.pt")
    receipt = json.loads(parent.with_name("report.json").read_text())
    if sha(parent) != receipt["last_sha256"]:
        raise ValueError("parent weights changed")
    model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True))
    initial = metrics(predict(model, c, y, offsets), y, c, offsets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    x, t, mask = cuda_batch(c, y, list(range(len(c))), offsets, 16384, None)
    history, step = [], 0
    tick = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 301):
        if time.monotonic() - tick > 55:
            step -= 1
            break
        model.train()
        model.global_blocks.eval()  # fixed probe: no attention dropout; cuDNN GRU remains trainable
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = binary_cds_loss(model(x), t, mask)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0 or step == 300:
            values = predict(model, c, y, offsets)
            score = metrics(values, y, c, offsets)
            h = dict(
                step=step,
                loss=float(loss.detach()),
                gradient_norm=float(norm),
                train=score,
                seconds=time.monotonic() - tick,
            )
            history.append(h)
            print(json.dumps(h), flush=True)
            if score["macro_f1"] >= 0.98 and score["macro_brier"] <= 0.01:
                break
    values = predict(model, c, y, offsets)
    np.savez_compressed(out / "predictions.npz", probabilities=values)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "probe_only.pt")
    write(
        out / "report.json",
        dict(
            status="COMPLETE_BOUNDED_TRAIN_MEMORIZATION_PROBE",
            initial=initial,
            final=metrics(values, y, c, offsets),
            history=history,
            steps=step,
            seconds=time.monotonic() - tick,
            parameters=sum(v.numel() for v in model.parameters()),
            peak_bytes=torch.cuda.max_memory_allocated(),
            parent_sha256=receipt["last_sha256"],
            runner_sha256=sha(__file__),
            scope="Optimistic fit on9fixedTRAINcrops with BCE,no augmentation/attention dropout; not a capacity theorem or generalization result",
            independent_test=False,
            checkpoint_promoted=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/gene_diagnosis_v6/fit_probe")
    run(parser.parse_args().out)
