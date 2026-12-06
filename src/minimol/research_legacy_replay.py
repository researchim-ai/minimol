"""Explicit GPU0 prediction replay with the legacy cuDNN-TF32/linear-FP32 settings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_model_recovery import runtime
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def replay(config, run, out):
    cfg = read_json(config)
    if cfg.get("schema") != "minimol_historical_prediction_replay_v1":
        raise ValueError("pinned historical replay required")
    paths = {}
    for key in ["inputs", "predictions"]:
        item = cfg[key]
        path = workspace_path(item["path"], "data" if key == "inputs" else "artifacts")
        if sha256_file(path) != item["sha256"]:
            raise ValueError("historical bytes changed")
        paths[key] = path
    if sha256_file(Path(run) / "report.json") != cfg["model_report_sha256"]:
        raise ValueError("recovered model report changed")
    if not torch.cuda.is_available():
        raise ValueError("explicit GPU0 legacy replay requires available CUDA")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.08, 0)
    # Match the original PyTorch defaults, not a looser error tolerance.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    model, meta, report = runtime(run)
    model = model.to("cuda:0")
    if report["kind"] == "edit":
        from minimol.training.reg_edit_engine import predict_edits

        columns = [
            "variant_id",
            "reference_id",
            "reference_sequence",
            "position_zero_based",
            "alt_index",
            "context_id",
            "split",
        ]
        frame = pd.read_parquet(paths["inputs"], columns=columns)
        frame = frame.loc[frame.split == "test"].reset_index(drop=True)
        values, _, _ = predict_edits(model, frame, meta["effect_scales"], torch.device("cuda:0"))
        identity = "variant_id"
    else:
        from minimol.training.reg_context_engine import ContextDataset, predict_context

        columns = ["sequence", "context_id", "object_id", "paired_evaluation_eligible", "split"]
        frame = pd.read_parquet(paths["inputs"], columns=columns)
        frame = frame.loc[
            (frame.split == "test") & frame.paired_evaluation_eligible
        ].drop_duplicates("object_id")
        frame = frame.reset_index(drop=True)
        frame["activity"] = 0.0  # Legacy collator placeholder;no experimental label read.
        means, stds = np.array(meta["means"]), np.array(meta["stds"])
        values = predict_context(
            model, ContextDataset(frame, means, stds), means, stds, torch.device("cuda:0")
        )
        identity = "object_id"
    saved = np.load(paths["predictions"], allow_pickle=False)
    if frame[identity].tolist() != saved[identity].tolist():
        raise ValueError("historical row order changed")
    error = float(abs(values - saved["mu"]).max())
    result = dict(
        schema="minimol_legacy_gpu_replay_v1",
        status="REPLAYED" if error <= 1e-5 else "REPLAY_MISMATCH",
        kind=report["kind"],
        records=len(frame),
        max_absolute_error=error,
        tolerance=1e-5,
        device="cuda:0",
        cudnn_allow_tf32=True,
        matmul_allow_tf32=False,
        source_pins=cfg,
        code_sha256=sha256_file(__file__),
        labels_read=False,
        training=False,
        new_quality_metrics=False,
        publication=False,
        scope="Legacy numeric-mode replay,not independent assessment;CPU full-FP32 may differ",
    )
    write_json(cache_destination(out, "artifacts"), result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        result = replay(args.config, args.run, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "REPLAYED" else 1
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        p.exit(2, f"legacy-replay: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
