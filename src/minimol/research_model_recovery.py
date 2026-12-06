"""Recover pinned own Edit/lentiMPRA pilots and replay predictions without reading targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def dependencies():
    paths = [
        "models/reg_edit.py",
        "models/reg_context.py",
        "models/reg_gated.py",
        "models/tiny_screen.py",
        "models/blocks.py",
        "training/reg_edit_engine.py",
        "training/reg_context_engine.py",
    ]
    return {p: sha256_file(Path(__file__).parent / p) for p in paths}


def recover(config, out):
    config = read_json(config)
    if config.get("schema") != "minimol_own_model_recovery_v1" or config["kind"] not in {
        "edit",
        "context",
    }:
        raise ValueError("reviewed own-model recovery config required")
    paths = {}
    for key in ["result", "checkpoint"]:
        item = config[key]
        path = workspace_path(item["path"], "artifacts")
        if sha256_file(path) != item["sha256"]:
            raise ValueError("historical result/checkpoint changed")
        paths[key] = path
    original = read_json(paths["result"])
    if (
        original["status"] != "completed"
        or original["checkpoint_sha256"] != config["checkpoint"]["sha256"]
    ):
        raise ValueError("completed result must pin the selected own checkpoint")
    # These are explicitly pinned, locally produced legacy checkpoints, never downloaded model code.
    blob = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
    meta = blob["metadata"]
    expected = "edit_reg_v1" if config["kind"] == "edit" else "reg_context_v1"
    if meta["model_family"] != expected:
        raise ValueError("model kind mismatch")
    from minimol.models.reg_context import ContextRegressor
    from minimol.models.reg_edit import EditRegressor

    if config["kind"] == "edit":
        keep = [
            "model_family",
            "mode",
            "contexts",
            "activity_contexts",
            "effect_scales",
            "param_count",
        ]
        model = EditRegressor(meta["contexts"], meta["activity_contexts"], meta["mode"])
    else:
        keep = ["model_family", "contexts", "means", "stds", "param_count"]
        model = ContextRegressor(meta["contexts"])
    for relative, sha in meta.get("source_hashes", {}).items():
        if relative.startswith("src/minimol/models/") and (WORKSPACE / relative).is_file():
            if sha256_file(WORKSPACE / relative) != sha:
                raise ValueError("original model implementation changed")
    model.load_state_dict(blob["model_state"])
    if sum(p.numel() for p in model.parameters()) != original["param_count"]:
        raise ValueError("recovered parameter count mismatch")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(model.state_dict(), out / "model.pt")
    write_json(out / "metadata.json", {key: meta[key] for key in keep})
    report = dict(
        schema="minimol_recovered_own_model_v1",
        kind=config["kind"],
        parameters=original["param_count"],
        rights="LOCAL_USE",
        release_decision="NOT_READY",
        source_result_sha256=config["result"]["sha256"],
        source_checkpoint_sha256=config["checkpoint"]["sha256"],
        files={name: sha256_file(out / name) for name in ["model.pt", "metadata.json"]},
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        training=False,
        evaluation_labels_read=False,
        publication=False,
        scope="Recovered own historical pilot;not a new fit or independent quality confirmation",
    )
    write_json(out / "report.json", report)
    return report


def runtime(run):
    root = workspace_path(run, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_recovered_own_model_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("recovery runtime changed")
    if set(report["files"]) != {"model.pt", "metadata.json"}:
        raise ValueError("inference file contract changed")
    for name, sha in report["files"].items():
        if sha256_file(root / name) != sha:
            raise ValueError("recovered weights/metadata changed")
    meta = read_json(root / "metadata.json")
    from minimol.models.reg_context import ContextRegressor
    from minimol.models.reg_edit import EditRegressor

    model = (
        EditRegressor(meta["contexts"], meta["activity_contexts"], meta["mode"])
        if report["kind"] == "edit"
        else ContextRegressor(meta["contexts"])
    )
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, meta, report


def predict(run, records):
    if not records:
        raise ValueError("nonempty explicit-context records required")
    torch.set_num_threads(2)
    model, meta, report = runtime(run)
    frame = pd.DataFrame(records)
    if "context" not in frame or not set(frame.context) <= set(meta["contexts"]):
        raise ValueError("known biological context required")
    frame["context_id"] = frame.context.map(meta["contexts"].index)
    if report["kind"] == "edit":
        from minimol.training.reg_edit_engine import predict_edits

        required = {"reference_id", "reference_sequence", "position_zero_based", "alt_index"}
        if not required <= set(frame):
            raise ValueError("reference identity/sequence,position and alternative index required")
        for row in frame.itertuples():
            if (
                not isinstance(row.reference_sequence, str)
                or set(row.reference_sequence) - set("ACGT")
                or not 4 <= len(row.reference_sequence) <= 10000
                or isinstance(row.position_zero_based, bool)
                or not isinstance(row.position_zero_based, int)
                or not 0 <= row.position_zero_based < len(row.reference_sequence)
                or isinstance(row.alt_index, bool)
                or not isinstance(row.alt_index, int)
                or not 0 <= row.alt_index < 4
            ):
                raise ValueError("valid SNV coordinates and directional reference required")
        if (
            frame.groupby("reference_id")
            .agg({"reference_sequence": "nunique", "context_id": "nunique"})
            .gt(1)
            .any()
            .any()
        ):
            raise ValueError("reference_id cannot alias sequences or contexts")
        mu, sigma, _ = predict_edits(model, frame, meta["effect_scales"], torch.device("cpu"))
        return [
            dict(
                prediction=float(v),
                residual_scale=float(s),
                units="experimental_variant_coefficient",
                uncertainty_kind="uncalibrated residual scale;not epistemic or clinical",
            )
            for v, s in zip(mu, sigma, strict=True)
        ]
    from minimol.training.reg_context_engine import ContextDataset, predict_context

    # The legacy Dataset requires a target column for collation;this zero is encoding-only,never a label/output.
    frame["activity"] = 0.0
    values = predict_context(
        model,
        ContextDataset(frame, np.array(meta["means"]), np.array(meta["stds"])),
        np.array(meta["means"]),
        np.array(meta["stds"]),
        torch.device("cpu"),
        average_rc=True,
    )
    return [
        dict(prediction=float(v), units="source_assay_activity", reverse_complement_average=True)
        for v in values
    ]


def replay(config, run, out):
    config = read_json(config)
    if config.get("schema") != "minimol_historical_prediction_replay_v1":
        raise ValueError("pinned historical replay required")
    paths = {}
    for key in ["inputs", "predictions"]:
        item = config[key]
        path = workspace_path(item["path"], "data" if key == "inputs" else "artifacts")
        if sha256_file(path) != item["sha256"]:
            raise ValueError("historical input/prediction bytes changed")
        paths[key] = path
    _, _, report = runtime(run)
    if sha256_file(Path(run) / "report.json") != config["model_report_sha256"]:
        raise ValueError("replayed model identity changed")
    columns = (
        [
            "variant_id",
            "reference_id",
            "reference_sequence",
            "position_zero_based",
            "alt_index",
            "context",
            "split",
        ]
        if report["kind"] == "edit"
        else [
            "sequence",
            "context_id",
            "context",
            "split",
            "object_id",
            "group_id",
            "paired_evaluation_eligible",
        ]
    )
    frame = pd.read_parquet(paths["inputs"], columns=columns)
    frame = frame.loc[frame.split == "test"]
    if report["kind"] == "context":
        frame = frame.loc[frame.paired_evaluation_eligible].drop_duplicates("object_id")
    frame = frame.reset_index(drop=True)
    saved = np.load(paths["predictions"], allow_pickle=False)
    identity = "variant_id" if report["kind"] == "edit" else "object_id"
    if frame[identity].tolist() != saved[identity].tolist():
        raise ValueError("historical prediction/input order changed")
    values = np.array([r["prediction"] for r in predict(run, frame.to_dict("records"))])
    error = float(np.max(np.abs(values - saved["mu"])))
    result = dict(
        schema="minimol_historical_prediction_replay_report_v1",
        status="REPLAYED" if error <= 1e-5 else "REPLAY_MISMATCH",
        kind=report["kind"],
        records=len(frame),
        max_absolute_error=error,
        tolerance=1e-5,
        source_pins=config,
        code_sha256=sha256_file(__file__),
        labels_read=False,
        new_metrics_computed=False,
        training=False,
        publication=False,
        scope="Previously scored heldout prediction replay only;not a new independent assessment",
    )
    write_json(cache_destination(out, "artifacts"), result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("recover")
    r.add_argument("config")
    r.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("run")
    replay_parser = sub.add_parser("replay")
    replay_parser.add_argument("config")
    replay_parser.add_argument("--run", required=True)
    replay_parser.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        if args.command == "recover":
            result = recover(args.config, args.out)
        elif args.command == "replay":
            result = replay(args.config, args.run, args.out)
        else:
            _, _, report = runtime(args.run)
            result = dict(status="VERIFIED_RECOVERED_MODEL", parameters=report["parameters"])
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if result.get("status") == "REPLAY_MISMATCH" else 0
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        p.exit(2, f"model-recovery: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
