"""Controlled RNA readout development study;no new test/human scoring.

Update loop below is a versioned copy of frozen masked training. Core layers,
initialization,mask/scaler/recipe are unchanged;only16position selection learns.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.nn import functional as F

from minimol import research_rna_masked as baseline
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_rna_masked_eval import cluster_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

metrics_runtime = baseline.metrics_runtime
checked_data = baseline.checked_data
setup = baseline.setup
tensors = baseline.tensors
outputs = baseline.outputs


class ProjectedGated(baseline.MaskedGated):
    def __init__(self):
        super().__init__()
        selector = torch.zeros(16, 100)
        selector[:, -16:] = torch.eye(16)
        self.position = nn.Parameter(selector)  # No RNG draw;paired initialization preserved.

    def forward(self, x, mask):
        x = self.stem(baseline.masked_input(x, mask)).masked_fill(~mask, 0)
        for gate, branch in zip(self.gates, self.branches, strict=True):
            x = (x + torch.sigmoid(gate)[None, :, None] * branch(x)).masked_fill(~mask, 0)
        count = mask.sum(2).clamp_min(1)
        mean = x.sum(2) / count
        maximum = x.masked_fill(~mask, torch.finfo(x.dtype).min).amax(2)
        projected = F.linear(x, self.position)
        features = torch.cat([mean, maximum, projected.flatten(1), count / 100], 1)
        return self.head(features).squeeze(1)


def network(family):
    if family == "fixed16":
        return baseline.network("masked_gated")
    if family != "projected16":
        raise ValueError("controlled readout family required")
    model = ProjectedGated()
    # Same module order and RNG draws as frozen baseline;position is a Parameter.
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def dependencies():
    return baseline.dependencies() | {
        "masked_runtime": sha256_file(baseline.__file__),
        "paired_runtime": sha256_file(
            Path(baseline.__file__).with_name("research_rna_masked_eval.py")
        ),
    }


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_readout_experiment_v1"]
    data: str
    data_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: Literal["fixed16", "projected16"]
    seed: Literal[11, 29, 47]
    batch: Literal[512, 1024]
    epochs: Literal[30] = 30


def learning_rate(epoch):
    return (
        0.001 if epoch <= 3 else 0.00005 + 0.00095 * (1 + math.cos(math.pi * (epoch - 3) / 27)) / 2
    )


def train(config, out, *, device="cpu", seconds=100, epoch_budget=30, resume=None):
    config = Experiment.model_validate(read_json(config))
    if not 1 <= seconds <= 120 or not 1 <= epoch_budget <= 30:
        raise ValueError("bounded time and epoch budget required")
    setup(device)
    root, _ = checked_data(config.data)
    if sha256_file(root / "report.json") != config.data_report_sha256:
        raise ValueError("locked data changed")
    out = cache_destination(out, "artifacts")
    t, v = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    stats = dict(
        mean=float(t.value.mean()),
        scale=max(float(t.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    x, mask = tensors(t.sequence, device)
    vx, vm = tensors(v.sequence, device)
    target = torch.tensor(
        (t.value.to_numpy(float) - stats["mean"]) / stats["scale"],
        dtype=torch.float32,
        device=device,
    )
    vy = v.value.to_numpy(float)
    torch.manual_seed(config.seed)
    model = network(config.family).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    generator = torch.Generator().manual_seed(config.seed)
    spec = dict(
        experiment=config.model_dump(),
        device=device,
        normalization=stats,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
    )
    history, best, best_key, best_epoch = [], None, None, 0
    if resume:
        blob = torch.load(
            workspace_path(resume, "artifacts"), map_location="cpu", weights_only=True
        )
        if blob["spec"] != spec or blob["completed_epochs"] >= config.epochs:
            raise ValueError("identical unfinished experiment/device required for resume")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        generator.set_state(blob["generator"])
        torch.set_rng_state(blob["cpu_rng"])
        if device == "cuda:0":
            torch.cuda.set_rng_state(blob["cuda_rng"], 0)
        history, best, best_key, best_epoch = (
            blob["history"],
            blob["best"],
            tuple(blob["best_key"]),
            blob["best_epoch"],
        )
    out.mkdir(parents=True)
    write_json(out / "experiment.json", config.model_dump())
    started, partial = time.monotonic(), 0
    for epoch in range(len(history) + 1, min(config.epochs, len(history) + epoch_budget) + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch)
        model.train()
        losses, interrupted = [], False
        for batch in torch.randperm(len(x), generator=generator).split(config.batch):
            if time.monotonic() - started >= seconds:
                interrupted, partial = True, len(losses)
                break
            idx = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x[idx], mask[idx]), target[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite masked-model loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if interrupted:
            break
        p = outputs(model, vx, vm, stats, device)
        metrics = metrics_runtime.metrics(vy, p)
        history.append(
            dict(
                epoch=epoch,
                learning_rate=learning_rate(epoch),
                train_loss=float(np.mean(losses)),
                validation=metrics,
            )
        )
        key = metrics["mae"], metrics["rmse"]
        if best_key is None or key < best_key:
            best, best_key, best_epoch = (
                {k: value.detach().cpu().clone() for k, value in model.state_dict().items()},
                key,
                epoch,
            )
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
        raise ValueError("no new complete epoch;resume last preserved checkpoint")
    blob = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(blob["best"])
    p = outputs(model, vx, vm, stats, device)
    torch.save(blob["best"], out / "model.pt")
    write_json(out / "normalization.json", stats)
    pd.DataFrame(dict(record_id=v.record_id, target=vy, prediction=p)).to_parquet(
        out / "validation_predictions.parquet", index=False
    )
    report = dict(
        schema="minimol_rna_readout_model_v1",
        family=config.family,
        seed=config.seed,
        parameters=sum(p.numel() for p in model.parameters()),
        status="COMPLETED_DEVELOPMENT" if len(history) == 30 else "INCOMPLETE_BUDGET",
        epochs=30,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        history=history,
        validation=metrics_runtime.metrics(vy, p),
        data=str(root),
        data_report_sha256=config.data_report_sha256,
        device=device,
        batch=config.batch,
        training_seconds=time.monotonic() - started,
        resumed_from=str(resume) if resume else None,
        partial_epoch_batches_discarded=partial,
        test_labels_read=False,
        human_labels_read=False,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        publication=False,
    )
    write_json(out / "report.json", report)
    write_json(
        out / "model_card.json",
        dict(
            schema="minimol_rna_readout_card_v1",
            report=report,
            scope="local development candidate;not independenttest/SOTA;chemistry inferred methods",
            source_rights="LOCAL_USE;no redistribution/model release approval",
        ),
    )
    return report


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_rna_readout_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
    ):
        raise ValueError("masked runtime changed")
    for name, sha in r["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError("masked artifact changed")
    model = network(r["family"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), r


def verify(run):
    setup("cpu")
    model, stats, r = runtime(run)
    root, _ = checked_data(r["data"])
    if sha256_file(root / "report.json") != r["data_report_sha256"]:
        raise ValueError("masked training data changed")
    t = pd.read_parquet(root / "train.parquet")
    expected_stats = dict(
        mean=float(t.value.mean()),
        scale=max(float(t.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    if stats != expected_stats:
        raise ValueError("TRAIN-only normalization changed")
    v = pd.read_parquet(root / "validation.parquet")
    x, mask = tensors(v.sequence, "cpu")
    p = outputs(model, x, mask, stats)
    saved = pd.read_parquet(workspace_path(run, "artifacts") / "validation_predictions.parquet")
    if (
        saved.record_id.tolist() != v.record_id.tolist()
        or not np.array_equal(saved.target, v.value)
        or not np.allclose(p, saved.prediction, atol=1e-5, rtol=0)
    ):
        raise ValueError("masked native replay changed")
    if (
        metrics_runtime.metrics(saved.target.to_numpy(float), saved.prediction.to_numpy(float))
        != r["validation"]
    ):
        raise ValueError("masked metrics changed")
    return dict(
        status="VERIFIED_MASKED_MODEL",
        rows=len(v),
        max_prediction_difference=float(np.max(abs(p - saved.prediction))),
        test_labels_read=False,
        human_labels_read=False,
    )


def predict(run, records):
    if not records or any(
        r.get("assay_id") != "GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U"
        for r in records
    ):
        raise ValueError("explicit matched variable-length assay required")
    setup("cpu")
    model, stats, _ = runtime(run)
    x, mask = tensors([r["sequence"] for r in records], "cpu")
    return [
        dict(prediction=float(p), units="ribosomes_per_mRNA")
        for p in outputs(model, x, mask, stats)
    ]


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_readout_protocol_v1"]
    data: str
    data_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    batch: Literal[512, 1024]
    controls: list[Pin] = Field(min_length=3, max_length=3)
    references: list[Pin] = Field(min_length=3, max_length=3)
    experiments: list[Pin] = Field(min_length=3, max_length=3)
    seeds: list[Literal[11, 29, 47]]
    heldout_scoring: Literal[False] = False
    human_fit: Literal[False] = False
    publication: Literal[False] = False


def preflight_protocol(path):
    protocol = Protocol.model_validate(read_json(path))
    if protocol.seeds != [11, 29, 47]:
        raise ValueError("exact predeclared seed order required")
    root, _ = checked_data(protocol.data)
    if sha256_file(root / "report.json") != protocol.data_report_sha256:
        raise ValueError("predeclared data changed")
    for key, family in [("controls", "masked_gated"), ("references", "masked_optimus")]:
        for pin, seed in zip(getattr(protocol, key), protocol.seeds, strict=True):
            model_path = workspace_path(pin.path, "artifacts")
            if sha256_file(model_path / "report.json") != pin.sha256:
                raise ValueError("frozen control/reference report changed")
            _, _, r = baseline.runtime(model_path)
            if (
                r["family"] != family
                or r["seed"] != seed
                or r["completed_epochs"] != 30
                or r["batch"] != protocol.batch
                or r["data_report_sha256"] != protocol.data_report_sha256
                or Path(r["data"]) != root
            ):
                raise ValueError("same completed controls/data/recipe required")
    for pin, seed in zip(protocol.experiments, protocol.seeds, strict=True):
        path = workspace_path(pin.path, "configs")
        if sha256_file(path) != pin.sha256:
            raise ValueError("predeclared experiment changed")
        e = Experiment.model_validate(read_json(path))
        if (
            e.family != "projected16"
            or e.seed != seed
            or e.batch != protocol.batch
            or e.data_report_sha256 != protocol.data_report_sha256
            or workspace_path(e.data, "artifacts") != root
        ):
            raise ValueError("same projected recipe/seed/data required")
    return protocol


def compute_summary(config):
    collection = read_json(config)
    if collection.get("schema") != "minimol_rna_readout_collection_v1":
        raise ValueError("readout collection required")
    pin = Pin.model_validate(collection["protocol"])
    if sha256_file(pin.path) != pin.sha256:
        raise ValueError("predeclared protocol changed")
    protocol = preflight_protocol(pin.path)
    root = workspace_path(protocol.data, "artifacts")
    validation = pd.read_parquet(root / "validation.parquet")
    seeds = protocol.seeds
    if set(collection["models"]) != set(map(str, seeds)):
        raise ValueError("three projected models required")
    frames = {"fixed16": [], "projected16": [], "reference": []}
    paths = {key: [] for key in frames}
    statistics = {}
    scalers = []
    diagnostics = {}
    for i, seed in enumerate(seeds):
        for key, path in [
            ("fixed16", protocol.controls[i].path),
            ("reference", protocol.references[i].path),
            ("projected16", collection["models"][str(seed)]),
        ]:
            path = workspace_path(path, "artifacts")
            model, stats, r = runtime(path) if key == "projected16" else baseline.runtime(path)
            if (
                r["seed"] != seed
                or r["completed_epochs"] != 30
                or r["batch"] != protocol.batch
                or r["data_report_sha256"] != protocol.data_report_sha256
            ):
                raise ValueError("same complete validation matrix required")
            if key == "projected16":
                if r["family"] != "projected16" or digest(
                    read_json(path / "experiment.json")
                ) != digest(
                    Experiment.model_validate(read_json(protocol.experiments[i].path)).model_dump()
                ):
                    raise ValueError("projected experiment changed")
                w = model.position.detach().numpy()
                diagnostics[str(seed)] = dict(
                    distal_weight_l1=float(abs(w[:, :84]).sum()),
                    selector_change_l2=float(np.linalg.norm(w - np.eye(100)[84:])),
                    scope="learned weights,not causal DNA importance",
                )
            frame = pd.read_parquet(path / "validation_predictions.parquet")
            if frame.record_id.tolist() != validation.record_id.tolist() or not np.array_equal(
                frame.target, validation.value
            ):
                raise ValueError("matched validation IDs/targets required")
            frames[key].append(frame)
            paths[key].append(dict(path=str(path), report_sha256=sha256_file(path / "report.json")))
            scalers.append(stats)
    if any(s != scalers[0] for s in scalers):
        raise ValueError("same TRAIN normalization required")
    for key, items in frames.items():
        metrics = [
            metrics_runtime.metrics(p.target.to_numpy(float), p.prediction.to_numpy(float))
            for p in items
        ]
        statistics[key] = dict(
            parameters=31681 if key == "projected16" else 30081 if key == "fixed16" else 714681,
            per_seed=dict(zip(map(str, seeds), metrics, strict=True)),
            mean_mae=float(np.mean([m["mae"] for m in metrics])),
            sample_std_mae=float(np.std([m["mae"] for m in metrics], ddof=1)),
        )
    errors = {
        key: np.mean([abs(p.target - p.prediction).to_numpy(float) for p in items], axis=0)
        for key, items in frames.items()
    }
    ranges = {}
    for lo, hi in [(25, 44), (45, 64), (65, 84), (85, 100)]:
        keep = validation.length.between(lo, hi).to_numpy()
        ranges[f"{lo}-{hi}"] = dict(
            rows=int(keep.sum()),
            mean_mae={
                key: float(errors[key][keep].mean()) if keep.any() else None for key in frames
            },
        )
    paired = cluster_delta(
        errors["projected16"] - errors["fixed16"], validation.group_id.to_numpy()
    )
    gain = 1 - statistics["projected16"]["mean_mae"] / statistics["fixed16"]["mean_mae"]
    return dict(
        schema="minimol_rna_readout_summary_v1",
        models=paths,
        statistics=statistics,
        rows=len(validation),
        groups=validation.group_id.nunique(),
        relative_mean_mae_gain=gain,
        paired_mean_seed_error=paired,
        all_pairs_lower_mae=all(
            a["mae"] < b["mae"]
            for a, b in zip(
                statistics["projected16"]["per_seed"].values(),
                statistics["fixed16"]["per_seed"].values(),
                strict=True,
            )
        ),
        development_criterion_passed=gain >= 0.02 and paired["ci95"][1] < 0,
        ranges=ranges,
        projection_diagnostics=diagnostics,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        collection=str(Path(config).resolve()),
        collection_sha256=sha256_file(config),
        protocol_sha256=pin.sha256,
        heldout_labels_parsed_this_stage=False,
        human_labels_parsed_this_stage=False,
        prior_test_already_viewed=True,
        target_fit=False,
        target_calibration=False,
        best_seed_selected=False,
        ensemble=False,
        publication=False,
        scope="previouslyselected development;conditional descriptive CI,not freshblind/SOTA",
    )


def summarize(config, out):
    report = compute_summary(config)
    out = cache_destination(out, "artifacts")
    write_json(out / "report.json", report)
    write_json(
        out / "series_card.json",
        dict(
            schema="minimol_rna_readout_evidence_v1",
            report=report,
            default_seed=11,
            weights_released=False,
            source_rights="LOCAL_USE;no model/data release approval",
        ),
    )
    return report


def verify_summary(run):
    root = workspace_path(run, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_readout_summary_v1"
        or compute_summary(report["collection"]) != report
    ):
        raise ValueError("readout summary changed")
    card = read_json(root / "series_card.json")
    if card["report"] != report or card["default_seed"] != 11 or card["weights_released"]:
        raise ValueError("readout evidence card changed")
    # Native verification may parse TRAIN/validation, never heldout targets.
    checked = []
    for item in report["models"]["projected16"]:
        checked.append(verify(item["path"]))
    return dict(
        status="VERIFIED_READOUT_DEVELOPMENT",
        models=3,
        rows=report["rows"],
        development_criterion_passed=report["development_criterion_passed"],
        max_prediction_difference=max(r["max_prediction_difference"] for r in checked),
        heldout_labels_parsed=False,
        human_labels_parsed=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--epoch-budget", type=int, default=30)
    p.add_argument("--resume")
    p = sub.add_parser("verify")
    p.add_argument("run")
    p = sub.add_parser("summarize")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify-summary")
    p.add_argument("run")
    a = parser.parse_args(argv)
    try:
        result = (
            train(
                a.config,
                a.out,
                device=a.device,
                seconds=a.seconds,
                epoch_budget=a.epoch_budget,
                resume=a.resume,
            )
            if a.command == "train"
            else verify(a.run)
            if a.command == "verify"
            else summarize(a.config, a.out)
            if a.command == "summarize"
            else verify_summary(a.run)
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-readout: {error}\n")


if __name__ == "__main__":
    main()
