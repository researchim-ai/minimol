"""One fixed30->90epoch continuation;preserve current model/Adam/RNG and parent best."""

import argparse
import json
import time
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.nn import functional as F

from minimol import research_rna_masked as masked
from minimol import research_rna_readout as readout
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

FAMILIES = ["fixed16", "projected16", "reference"]


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_convergence_experiment_v1"]
    parent: str
    parent_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: Literal["fixed16", "projected16", "reference"]
    seed: Literal[11, 29, 47]
    epochs: Literal[90] = 90
    learning_rate: Literal[0.00005] = 0.00005


def dependencies():
    return dict(masked=sha256_file(masked.__file__), readout=sha256_file(readout.__file__))


def network(family):
    if family == "projected16":
        return readout.network("projected16")
    if family not in {"fixed16", "reference"}:
        raise ValueError("fixed family required")
    return masked.network("masked_gated" if family == "fixed16" else "masked_optimus")


def parent(config):
    root = workspace_path(config.parent, "artifacts")
    if (
        sha256_file(root / "report.json") != config.parent_report_sha256
        or sha256_file(root / "checkpoint.pt") != config.parent_checkpoint_sha256
    ):
        raise ValueError("pinned parent report/checkpoint changed")
    loader = readout.runtime if config.family == "projected16" else masked.runtime
    _, stats, r = loader(root)
    expected = {
        "fixed16": "masked_gated",
        "projected16": "projected16",
        "reference": "masked_optimus",
    }[config.family]
    if (
        r["family"] != expected
        or r["seed"] != config.seed
        or r["completed_epochs"] != 30
        or r["epochs"] != 30
    ):
        raise ValueError("complete matched30epoch parent required")
    blob = torch.load(root / "checkpoint.pt", map_location="cpu", weights_only=True)
    if (
        blob["completed_epochs"] != 30
        or blob["history"] != r["history"]
        or blob["best_epoch"] != r["best_epoch"]
        or blob["spec"]["experiment"] != read_json(root / "experiment.json")
        or blob["spec"]["normalization"] != stats
        or blob["spec"]["device"] != r["device"]
    ):
        raise ValueError("parent optimizer/model/RNG/spec mismatch")
    return root, stats, r, blob


def train(config, out, *, device="cpu", seconds=100, epoch_budget=60, resume=None):
    config = Experiment.model_validate(read_json(config))
    if not 1 <= seconds <= 120 or not 1 <= epoch_budget <= 60:
        raise ValueError("bounded continuation required")
    masked.setup(device)
    _, stats, pr, blob = parent(config)
    if pr["device"] != device:
        raise ValueError("same parent device required for continuation")
    root, _ = masked.checked_data(pr["data"])
    if sha256_file(root / "report.json") != pr["data_report_sha256"]:
        raise ValueError("parent data changed")
    t, v = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    fit_stats = dict(
        mean=float(t.value.mean()),
        scale=max(float(t.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    if stats != fit_stats:
        raise ValueError("TRAIN-only scaler mismatch")
    x, mask = masked.tensors(t.sequence, device)
    vx, vm = masked.tensors(v.sequence, device)
    y = torch.tensor(
        (t.value.to_numpy(float) - stats["mean"]) / stats["scale"],
        dtype=torch.float32,
        device=device,
    )
    vy = v.value.to_numpy(float)
    model = network(config.family).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8
    )
    spec = dict(
        experiment=config.model_dump(),
        device=device,
        normalization=stats,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
    )
    if resume:
        blob = torch.load(
            workspace_path(resume, "artifacts"), map_location="cpu", weights_only=True
        )
        if blob["spec"] != spec or not 30 < blob["completed_epochs"] < 90:
            raise ValueError("same unfinished continuation required")
    model.load_state_dict(blob["model"])
    optimizer.load_state_dict(blob["optimizer"])
    generator = torch.Generator()
    generator.set_state(blob["generator"])
    torch.set_rng_state(blob["cpu_rng"])
    if device == "cuda:0":
        torch.cuda.set_rng_state(blob["cuda_rng"], 0)
    history = blob["history"]
    best = blob["best"]
    best_key = tuple(blob["best_key"])
    best_epoch = blob["best_epoch"]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "experiment.json", config.model_dump())
    started = time.monotonic()
    partial = 0
    for epoch in range(len(history) + 1, min(90, len(history) + epoch_budget) + 1):
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate
        model.train()
        losses = []
        interrupted = False
        for batch in torch.randperm(len(x), generator=generator).split(pr["batch"]):
            if time.monotonic() - started >= seconds:
                interrupted = True
                partial = len(losses)
                break
            idx = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x[idx], mask[idx]), y[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite continuation loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if interrupted:
            break
        p = masked.outputs(model, vx, vm, stats, device)
        metrics = masked.metrics_runtime.metrics(vy, p)
        history.append(
            dict(
                epoch=epoch,
                learning_rate=config.learning_rate,
                train_loss=float(np.mean(losses)),
                validation=metrics,
            )
        )
        key = metrics["mae"], metrics["rmse"]
        if key < best_key:
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
            best_key = key
            best_epoch = epoch
        blob = dict(
            spec=spec,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            generator=generator.get_state(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(0) if device == "cuda:0" else None,
            completed_epochs=epoch,
            history=history,
            best=best,
            best_key=list(best_key),
            best_epoch=best_epoch,
        )
        torch.save(blob, out / "checkpoint.part")
        (out / "checkpoint.part").replace(out / "checkpoint.pt")
        write_json(
            out / "progress.json",
            dict(completed_epochs=epoch, best_epoch=best_epoch, best_mae=best_key[0]),
        )
    if not (out / "checkpoint.pt").exists():
        raise ValueError("no new complete epoch;parent preserved")
    blob = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(blob["best"])
    p = masked.outputs(model, vx, vm, stats, device)
    torch.save(blob["best"], out / "model.pt")
    write_json(out / "normalization.json", stats)
    pd.DataFrame(dict(record_id=v.record_id, target=vy, prediction=p)).to_parquet(
        out / "validation_predictions.parquet", index=False
    )
    report = dict(
        schema="minimol_rna_convergence_model_v1",
        family=config.family,
        seed=config.seed,
        parameters=sum(w.numel() for w in model.parameters()),
        status="COMPLETED_DEVELOPMENT" if len(history) == 90 else "INCOMPLETE_BUDGET",
        epochs=90,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        history=history,
        validation=masked.metrics_runtime.metrics(vy, p),
        parent=config.parent,
        parent_report_sha256=config.parent_report_sha256,
        parent_checkpoint_sha256=config.parent_checkpoint_sha256,
        parent_best_mae=pr["validation"]["mae"],
        data=str(root),
        data_report_sha256=pr["data_report_sha256"],
        batch=pr["batch"],
        device=device,
        current_parent_state_used=True,
        optimizer_and_rng_preserved=True,
        parent_best_retained=True,
        training_seconds=time.monotonic() - started,
        resumed_from=str(resume) if resume else None,
        partial_epoch_batches_discarded=partial,
        heldout_labels_parsed=False,
        human_labels_parsed=False,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        publication=False,
    )
    write_json(out / "report.json", report)
    write_json(
        out / "model_card.json",
        dict(
            schema="minimol_rna_convergence_card_v1",
            report=report,
            scope="developmentonly;previous test viewed;LOCAL_USE,no release approval",
        ),
    )
    return report


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_rna_convergence_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
    ):
        raise ValueError("continuation runtime changed")
    for name, sha in r["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("continuation artifact changed")
    model = network(r["family"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), r


def verify(run):
    masked.setup("cpu")
    model, stats, r = runtime(run)
    root, _ = masked.checked_data(r["data"])
    if sha256_file(root / "report.json") != r["data_report_sha256"]:
        raise ValueError("continuation data changed")
    t = pd.read_parquet(root / "train.parquet")
    v = pd.read_parquet(root / "validation.parquet")
    if stats != dict(
        mean=float(t.value.mean()),
        scale=max(float(t.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    ):
        raise ValueError("scaler changed")
    x, m = masked.tensors(v.sequence, "cpu")
    p = masked.outputs(model, x, m, stats)
    saved = pd.read_parquet(workspace_path(run, "artifacts") / "validation_predictions.parquet")
    if (
        saved.record_id.tolist() != v.record_id.tolist()
        or not np.array_equal(saved.target, v.value)
        or not np.allclose(p, saved.prediction, atol=1e-5, rtol=0)
        or masked.metrics_runtime.metrics(
            saved.target.to_numpy(float), saved.prediction.to_numpy(float)
        )
        != r["validation"]
    ):
        raise ValueError("continuation native replay changed")
    if r["validation"]["mae"] > r["parent_best_mae"]:
        raise ValueError("parent best discarded")
    return dict(
        status="VERIFIED_CONTINUATION",
        rows=len(v),
        max_prediction_difference=float(abs(p - saved.prediction).max()),
        heldout_labels_parsed=False,
        human_labels_parsed=False,
    )


def predict(run, records):
    if not records or any(
        r.get("assay_id") != "GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U"
        for r in records
    ):
        raise ValueError("matched variable assay required")
    masked.setup("cpu")
    model, stats, _ = runtime(run)
    x, m = masked.tensors([r["sequence"] for r in records], "cpu")
    return [
        dict(prediction=float(p), units="ribosomes_per_mRNA")
        for p in masked.outputs(model, x, m, stats)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--epoch-budget", type=int, default=60)
    p.add_argument("--resume")
    p = sub.add_parser("verify")
    p.add_argument("run")
    a = parser.parse_args(argv)
    try:
        result = (
            verify(a.run)
            if a.command == "verify"
            else train(
                a.config,
                a.out,
                device=a.device,
                seconds=a.seconds,
                epoch_budget=a.epoch_budget,
                resume=a.resume,
            )
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-convergence: {error}\n")


if __name__ == "__main__":
    main()
