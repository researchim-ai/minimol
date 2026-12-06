"""One fixed source50nt->variableRNA transfer recipe;matched source data for both models."""

import argparse
import json
import time
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.nn import functional as F

from minimol import research_rna_confirmation as confirmation
from minimol import research_rna_development as development
from minimol import research_rna_grouped as grouped
from minimol import research_rna_masked as masked
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

metrics_runtime = masked.metrics_runtime
checked_data = masked.checked_data
setup = masked.setup
tensors = masked.tensors
outputs = masked.outputs


class FullGated(grouped.GroupedGated):
    def __init__(self):
        super().__init__()
        del self.position
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3200, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(self, x, mask):
        x = masked.masked_input(x, mask)
        x = F.silu(self.stem[1](self.stem[0](x), mask))
        for gate, branch in zip(self.gates, self.branches, strict=True):
            b = F.silu(branch[1](branch[0](x), mask))
            x = (x + torch.sigmoid(gate)[None, :, None] * b).masked_fill(~mask, 0)
        return self.head(x).squeeze(1)


def load_source(path, sha, seed, family):
    path = workspace_path(path, "artifacts")
    if sha256_file(path / "report.json") != sha:
        raise ValueError("pretrained source report changed")
    r = read_json(path / "report.json")
    loader = (
        development.runtime
        if r.get("schema") == "minimol_rna_development_model_v1"
        else confirmation.runtime
    )
    model, stats, r = loader(path)
    if (
        r["seed"] != seed
        or r["completed_epochs"] != 30
        or r["architecture"] != ("gated37k" if family == "gated63k" else "optimus_style")
    ):
        raise ValueError("matched completed same-seed source required")
    return model.state_dict(), r


def network(family, path, sha, seed):
    if family not in {"gated63k", "reference"}:
        raise ValueError("two fixed transfer families required")
    source, _ = load_source(path, sha, seed, family)
    model = FullGated() if family == "gated63k" else masked.network("masked_optimus")
    state = model.state_dict()
    if family == "gated63k":
        for key in state:
            if key == "head.1.weight":
                state[key].zero_()
                state[key].view(16, 32, 100)[:, :, -50:] = source[key].view(16, 32, 50)
            else:
                state[key] = source[key.replace(".norm.", ".")].clone()
    else:
        for i, j in [(0, 1), (1, 4), (2, 7)]:
            for k in ["weight", "bias"]:
                state[f"convs.{i}.{k}"] = source[f"convs.{j}.{k}"].clone()
        state["head.0.weight"].zero_()
        state["head.0.weight"].view(40, 100, 120)[:, -50:, :] = source["head.0.weight"].view(
            40, 50, 120
        )
        for k in ["head.0.bias", "head.3.weight", "head.3.bias"]:
            state[k] = source[k].clone()
    model.load_state_dict(state)
    return model


def dependencies():
    return {
        name: sha256_file(module.__file__)
        for name, module in dict(
            masked=masked, grouped=grouped, development=development, confirmation=confirmation
        ).items()
    }


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_pretrained_experiment_v1"]
    data: str
    data_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: Literal["gated63k", "reference"]
    seed: Literal[11, 29, 47]
    batch: Literal[512, 1024]
    source: str
    source_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    epochs: Literal[90] = 90


def learning_rate(epoch):
    return 0.0001


def train(config, out, *, device="cpu", seconds=100, epoch_budget=90, resume=None):
    config = Experiment.model_validate(read_json(config))
    if not 1 <= seconds <= 120 or not 1 <= epoch_budget <= 90:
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
    model = network(config.family, config.source, config.source_report_sha256, config.seed).to(
        device
    )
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
        schema="minimol_rna_pretrained_model_v1",
        family=config.family,
        seed=config.seed,
        parameters=sum(p.numel() for p in model.parameters()),
        status="COMPLETED_DEVELOPMENT" if len(history) == 90 else "INCOMPLETE_BUDGET",
        epochs=90,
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
            schema="minimol_rna_pretrained_card_v1",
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
        r.get("schema") != "minimol_rna_pretrained_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
    ):
        raise ValueError("masked runtime changed")
    for name, sha in r["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError("masked artifact changed")
    cfg = Experiment.model_validate(read_json(root / "experiment.json"))
    model = network(cfg.family, cfg.source, cfg.source_report_sha256, cfg.seed)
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
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("config")
    t.add_argument("--out", required=True)
    t.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    t.add_argument("--seconds", type=int, default=100)
    t.add_argument("--epoch-budget", type=int, default=90)
    t.add_argument("--resume")
    t = sub.add_parser("verify")
    t.add_argument("run")
    a = p.parse_args(argv)
    try:
        r = (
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
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"rna-pretrained: {error}\n")


if __name__ == "__main__":
    main()
