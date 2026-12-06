#!/usr/bin/env python3
"""JSONL DNA to three raw MPRA activities with pinned compressed research weights."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from minimol.reg_ensemble_runtime import CELLS, predict_sequences
from minimol.reg_lowrank_runtime import load_lowrank
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sha256", required=True)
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
    model, metadata = load_lowrank(args.checkpoint, args.sha256, args.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(args.input).open() as source, partial.open("x") as destination:
        while lines := list(itertools.islice(source, args.batch_size)):
            rows = [json.loads(line) for line in lines]
            if any(
                not isinstance(row, dict)
                or set(row) != {"id", "sequence"}
                or not isinstance(row["id"], str)
                for row in rows
            ):
                raise ValueError("exactly string id and DNA sequence required")
            mu = predict_sequences(model, [row["sequence"] for row in rows], args.batch_size)
            for row, values in zip(rows, mu, strict=True):
                destination.write(
                    json.dumps({"id": row["id"], "activity": dict(zip(CELLS, values, strict=True))})
                    + "\n"
                )
                count += 1
    if not count:
        raise ValueError("empty input")
    partial.replace(out)
    atomic_json(
        sidecar,
        {
            "parameters": model.parameter_count,
            "checkpoint_sha256": args.sha256,
            "input_sha256": sha256_file(args.input),
            "output_sha256": sha256_file(out),
            "rows": count,
            "units": "log2 fold change",
            "context": "Gosai public MPRA reporter",
            "license_status": metadata["license_status"],
            "release": "RESEARCH_ONLY_NOT_PUBLIC_RELEASE",
            "device": args.device,
            "probability_calibration_applied": False,
        },
    )
    print(json.dumps({"status": "completed", "rows": count, "output": str(out)}))


if __name__ == "__main__":
    main()
