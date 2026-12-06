"""Versioned mask-aware RNA25..100 models and bounded, resumable matched training."""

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

from minimol import research_rna_rank as metrics_runtime
from minimol import research_rna_variable as data_runtime
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

FAMILIES = ["masked_gated", "masked_optimus"]


def masked_input(x, mask):
    if (
        x.ndim != 3
        or x.shape[1:] != (4, 100)
        or mask.shape != (len(x), 1, 100)
        or mask.dtype != torch.bool
    ):
        raise ValueError("batch4x100 and boolean batch1x100 mask required")
    lengths = mask.sum(2)
    if torch.any((lengths < 25) | (lengths > 100)) or torch.any(mask[:, :, :-1] & ~mask[:, :, 1:]):
        raise ValueError("mask must mark a contiguous CDS-aligned suffix of25..100 positions")
    return x.masked_fill(~mask, 0)


class PositionNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class MaskedGated(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, 32, 7, padding=3), PositionNorm(), nn.SiLU())
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(32, 32, 5, padding=2 * d, dilation=d), PositionNorm(), nn.SiLU()
                )
                for d in [2, 4]
            ]
        )
        self.gates = nn.Parameter(torch.zeros(2, 32))
        self.head = nn.Sequential(
            nn.Linear(577, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1)
        )

    def forward(self, x, mask):
        x = self.stem(masked_input(x, mask)).masked_fill(~mask, 0)
        for gate, branch in zip(self.gates, self.branches, strict=True):
            x = (x + torch.sigmoid(gate)[None, :, None] * branch(x)).masked_fill(~mask, 0)
        count = mask.sum(2).clamp_min(1)
        mean = x.sum(2) / count
        maximum = x.masked_fill(~mask, torch.finfo(x.dtype).min).amax(2)
        features = torch.cat([mean, maximum, x[:, :, -16:].flatten(1), count / 100], 1)
        return self.head(features).squeeze(1)


class MaskedOptimus(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(4, 120, 8), nn.Conv1d(120, 120, 8), nn.Conv1d(120, 120, 8)]
        )
        self.head = nn.Sequential(
            nn.Linear(12000, 40), nn.ReLU(), nn.Dropout(0.2), nn.Linear(40, 1)
        )

    def forward(self, x, mask):
        x = masked_input(x, mask)
        for conv in self.convs:
            x = F.relu(conv(F.pad(x, (3, 4)))).masked_fill(~mask, 0)
        return self.head(x.transpose(1, 2).reshape(len(x), 12000)).squeeze(1)


def network(family):
    if family not in FAMILIES:
        raise ValueError("reviewed masked architecture required")
    model = MaskedGated() if family == "masked_gated" else MaskedOptimus()
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def dependencies():
    return dict(
        data_runtime=sha256_file(data_runtime.__file__),
        metrics_runtime=sha256_file(metrics_runtime.__file__),
    )


def checked_data(run):
    data_runtime.verify(run)  # Hash heldout files, but never parse their labels.
    return workspace_path(run, "artifacts"), read_json(Path(run) / "report.json")


def setup(device):
    torch.set_num_threads(2)
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("only CPU or explicitly selected GPU0 supported")
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("GPU0 unavailable")
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.08, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def tensors(sequences, device):
    x, mask = data_runtime.encode(sequences)
    return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)


def outputs(model, x, mask, stats, device="cpu"):
    model.eval()
    with torch.no_grad():
        result = [
            model(x[i : i + 512].to(device), mask[i : i + 512].to(device)).cpu().numpy()
            for i in range(0, len(x), 512)
        ]
    return np.concatenate(result).astype(float) * stats["scale"] + stats["mean"]


def benchmark(out):
    """Synthetic timing only: no study records/labels and no saved trained weights."""
    setup("cuda:0")
    out = cache_destination(out, "artifacts")
    results = []
    for family in FAMILIES:
        for batch in [512, 1024]:
            torch.manual_seed(11)
            model = network(family).to("cuda:0")
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            x = (
                F.one_hot(torch.randint(4, (batch, 100), device="cuda:0"), 4)
                .transpose(1, 2)
                .float()
            )
            mask = torch.ones((batch, 1, 100), dtype=torch.bool, device="cuda:0")
            durations = []
            try:
                torch.cuda.reset_peak_memory_stats()
                for step in range(7):
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(x, mask).square().mean()
                    loss.backward()
                    optimizer.step()
                    torch.cuda.synchronize()
                    if step >= 2:
                        durations.append(time.monotonic() - start)
                seconds = float(np.median(durations))
                results.append(
                    dict(
                        family=family,
                        batch=batch,
                        status="MEASURED",
                        median_step_seconds=seconds,
                        examples_per_second=batch / seconds,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    )
                )
            except torch.cuda.OutOfMemoryError:
                results.append(dict(family=family, batch=batch, status="OOM_WITHIN_8_PERCENT"))
            del model, optimizer, x, mask
            torch.cuda.empty_cache()
    scores = {}
    for batch in [512, 1024]:
        rows = [r for r in results if r["batch"] == batch and r["status"] == "MEASURED"]
        if len(rows) == 2:
            scores[batch] = sum(1 / r["examples_per_second"] for r in rows)
    if not scores:
        raise ValueError("no matched batch fits allocation;review memory before training")
    report = dict(
        schema="minimol_rna_masked_throughput_v1",
        results=results,
        selected_batch=min(scores, key=scores.get),
        device="cuda:0",
        allocator_fraction=0.08,
        code_sha256=sha256_file(__file__),
        labels_read=False,
        scientific_training=False,
        choice="minimize summed per-example time across both architectures",
        publication=False,
    )
    write_json(out / "report.json", report)
    return report


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_masked_experiment_v1"]
    data: str
    data_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: Literal["masked_gated", "masked_optimus"]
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
        schema="minimol_rna_masked_model_v1",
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
            schema="minimol_rna_masked_card_v1",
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
        r.get("schema") != "minimol_rna_masked_model_v1"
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("benchmark")
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--epoch-budget", type=int, default=30)
    p.add_argument("--resume")
    p = sub.add_parser("verify")
    p.add_argument("run")
    args = parser.parse_args(argv)
    try:
        r = (
            benchmark(args.out)
            if args.command == "benchmark"
            else verify(args.run)
            if args.command == "verify"
            else train(
                args.config,
                args.out,
                device=args.device,
                seconds=args.seconds,
                epoch_budget=args.epoch_budget,
                resume=args.resume,
            )
        )
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-masked: {error}\n")


if __name__ == "__main__":
    main()
