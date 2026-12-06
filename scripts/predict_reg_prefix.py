#!/usr/bin/env python3
"""Predict raw reporter activity from JSONL{id,sequence} with pinned research weights."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from minimol.reg_ensemble_runtime import CELLS, predict_sequences
from minimol.reg_prefix_runtime import load_prefix
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="configs/models/reg_prefix_research_v1.json")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("positive batch size required")
    torch.set_num_threads(2)
    out = Path(args.out)
    sidecar = Path(str(out) + ".metadata.json")
    temporary = Path(str(out) + ".partial")
    if any(path.exists() for path in [out, sidecar, temporary]):
        raise ValueError("output or partial output already exists; preserve prior inference")
    model, manifest = load_prefix(args.manifest, args.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(args.input).open() as source, temporary.open("x") as destination:
        while lines := list(itertools.islice(source, args.batch_size)):
            rows = [json.loads(line) for line in lines]
            if any(
                not isinstance(row, dict)
                or set(row) != {"id", "sequence"}
                or not isinstance(row["id"], str)
                for row in rows
            ):
                raise ValueError("each input row must contain exactly string id and DNA sequence")
            prediction = predict_sequences(
                model, [row["sequence"] for row in rows], args.batch_size
            )
            for row, mu in zip(rows, prediction, strict=True):
                destination.write(
                    json.dumps({"id": row["id"], "activity": dict(zip(CELLS, mu, strict=True))})
                    + "\n"
                )
                count += 1
    if count == 0:
        raise ValueError("empty input")
    temporary.replace(out)
    atomic_json(
        sidecar,
        {
            "model_id": manifest["model_id"],
            "parameters": model.parameter_count,
            "rows": count,
            "assays": CELLS,
            "units": manifest["units"],
            "assay_context": manifest["context"],
            "manifest_sha256": sha256_file(args.manifest),
            "components": manifest["components"],
            "device": args.device,
            "probability_calibration_applied": False,
            "scope": "raw research reporter activity",
            "input_sha256": sha256_file(args.input),
            "output_sha256": sha256_file(out),
        },
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "rows": count,
                "predictions": str(out),
                "metadata": str(sidecar),
            }
        )
    )


if __name__ == "__main__":
    main()
