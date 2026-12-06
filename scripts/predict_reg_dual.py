#!/usr/bin/env python3
"""JSONL DNA inference with the pinned five-view research mixture."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from minimol.reg_dual_runtime import load_dual
from minimol.reg_ensemble_runtime import CELLS, predict_sequences
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="configs/models/reg_dual_research_v1.json")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("positive batch size required")
    out = Path(args.out)
    partial = Path(str(out) + ".partial")
    sidecar = Path(str(out) + ".metadata.json")
    if any(p.exists() for p in [out, partial, sidecar]):
        raise ValueError("preserve existing inference outputs")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, meta = load_dual(args.manifest, args.manifest_sha256, args.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(args.input).open() as source, partial.open("x") as destination:
        while lines := list(itertools.islice(source, args.batch_size)):
            rows = [json.loads(line) for line in lines]
            if any(
                not isinstance(r, dict)
                or set(r) != {"id", "sequence"}
                or not isinstance(r["id"], str)
                for r in rows
            ):
                raise ValueError("exact string id and DNA sequence required")
            values = predict_sequences(model, [r["sequence"] for r in rows], args.batch_size)
            for row, mu in zip(rows, values, strict=True):
                destination.write(
                    json.dumps(dict(id=row["id"], activity=dict(zip(CELLS, mu, strict=True))))
                    + "\n"
                )
                count += 1
    if not count:
        raise ValueError("empty input")
    partial.replace(out)
    atomic_json(
        sidecar,
        dict(
            rows=count,
            parameters=model.parameter_count,
            forward_views=5,
            manifest_sha256=sha256_file(args.manifest),
            input_sha256=sha256_file(args.input),
            output_sha256=sha256_file(out),
            units="log2 fold change",
            context="Gosai public MPRA reporter",
            license_status=meta["license_status"],
            release="RESEARCH_ONLY_NOT_PUBLIC_RELEASE",
            device=args.device,
            strict_fp32=True,
            probability_calibration_applied=False,
        ),
    )
    print(json.dumps(dict(status="completed", rows=count, output=str(out))))


if __name__ == "__main__":
    main()
