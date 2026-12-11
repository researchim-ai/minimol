"""Bounded backward-only memory admission for the proposed recurrent branch."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from train_gene_multigenus_v2 import cuda_batch
from train_gene_warmup_v1 import loss_fn

from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext


def profile_pair(model, codes, labels, size, length):
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x, y, mask = cuda_batch(codes, labels, list(range(size)), [0] * size, length, None)
    torch.cuda.synchronize()
    tick = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y, mask)
    loss.backward()
    torch.cuda.synchronize()
    value = dict(
        length=length,
        batch=size,
        seconds=time.monotonic() - tick,
        peak_bytes=torch.cuda.max_memory_allocated(),
        loss=float(loss.detach()),
    )
    if not torch.isfinite(loss) or any(
        p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()
    ):
        raise ValueError("nonfinite or missing gradients")
    model.zero_grad(set_to_none=True)
    return value


def run(out):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 22 * 1024**3:
        raise ValueError("22GiB free host GPU required for bounded profile")
    free = torch.cuda.mem_get_info()[0]
    torch.set_num_threads(2)
    torch.manual_seed(41)
    model = GeneContext().cuda().train()
    root = Path("artifacts/gene_multigenus_v2/data")
    codes = np.load(root / "train_codes.npy", mmap_mode="r")
    labels = np.load(root / "train_labels.npy", mmap_mode="r")
    values, selected = [], None
    for pair in [(32, 16), (64, 32)]:
        items = []
        try:
            for size, length in zip(pair, [16384, 32768], strict=True):
                items.append(profile_pair(model, codes, labels, size, length))
            admitted = all(x["peak_bytes"] < free * 0.88 for x in items)
            values.append(dict(pair=pair, admitted=admitted, measurements=items))
            if admitted:
                selected = pair
        except torch.cuda.OutOfMemoryError:
            values.append(dict(pair=pair, admitted=False, error="CUDA_OOM"))
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
    if selected is None:
        raise ValueError("no admitted batch pair")
    write(
        out,
        dict(
            parameters=sum(x.numel() for x in model.parameters()),
            free_bytes=free,
            selected_batch_by_length=dict(zip(["16384", "32768"], selected, strict=True)),
            profiles=values,
            optimizer_steps=0,
            device=torch.cuda.get_device_name(),
            source="TRAIN-only backward; no validation or fitting",
        ),
    )
    print(json.dumps(values), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    run(parser.parse_args().out)
