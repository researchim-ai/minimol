"""RNA development-only selection: fixed recipes, protected heldout inputs, durable state."""

import argparse
import hashlib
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

from minimol import research_rna_rank as frozen
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


class Gated37k(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, 32, 7, padding=3), nn.GroupNorm(4, 32), nn.SiLU())
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(32, 32, 5, padding=2 * d, dilation=d), nn.GroupNorm(4, 32), nn.SiLU()
                )
                for d in [2, 4]
            ]
        )
        self.gates = nn.Parameter(torch.zeros(2, 32))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1600, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (4, 50):
            raise ValueError("exact batch,4,50 required")
        x = self.stem(x)
        for gate, branch in zip(self.gates, self.branches, strict=True):
            x = x + torch.sigmoid(gate)[None, :, None] * branch(x)
        return self.head(x).squeeze(1)


def network(name):
    if name != "gated37k":
        return frozen.network(name)
    model = Gated37k()
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return model


def dependencies():
    return frozen.dependencies() | {"rank_runtime": sha256_file(frozen.__file__)}


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_development_experiment_v1"] = (
        "minimol_rna_development_experiment_v1"
    )
    data: str
    data_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    architecture: Literal["minimol40k", "gated37k", "optimus_style"]
    epochs: Literal[3, 30]
    seed: Literal[11] = 11


def split_development(train, test_inputs, validation_rows):
    if not 1 <= validation_rows < len(train) or train.record_id.duplicated().any():
        raise ValueError("unique original train and nonempty development split required")
    if set(train.record_id) & set(test_inputs.record_id):
        raise ValueError("parent exact train/test identity overlap")
    # Parent train is in read-depth order; validation is its highest-coverage prefix.
    validation = train.iloc[:validation_rows].copy().reset_index(drop=True)
    candidate = train.iloc[validation_rows:].copy().reset_index(drop=True)
    protected = pd.concat([validation[["sequence"]], test_inputs[["sequence"]]], ignore_index=True)
    eligibility = frozen.source.exclude_neighbors(candidate.sequence, protected.sequence)
    kept = np.array(eligibility) == "eligible_unseen_distance_at_least_two"
    fit = candidate[kept].reset_index(drop=True)
    if len(fit) < 2:
        raise ValueError("insufficient training after neighbor exclusion")
    audit = dict(
        parent_train_rows=len(train),
        validation_rows=len(validation),
        candidate_fit_rows=len(candidate),
        fit_rows=len(fit),
        excluded_fit_rows=int((~kept).sum()),
        rule="read-ranked top20k of original train as validation;drop fit exact/Hamming1 neighbors of validation and original test inputs",
        outer_test_inputs_used_for_identity_firewall=True,
        outer_test_labels_parsed=False,
        sequence_family_or_indel_guarantee=False,
    )
    return fit, validation, audit


def prepare(parent, out):
    root, manifest = frozen.checked_data(parent)
    if manifest["train_rows"] != 260000 or manifest["test_rows"] != 20000:
        raise ValueError("full frozen rank cohort required")
    frame = pd.read_parquet(root / "train.parquet")
    # Inputs only for identity exclusion; no old test labels or score files are parsed.
    test_inputs = pd.read_parquet(root / "test_inputs.parquet")
    train, validation, audit = split_development(frame, test_inputs, 20000)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    train.to_parquet(out / "train.parquet", index=False)
    validation.to_parquet(out / "validation.parquet", index=False)
    report = dict(
        schema="minimol_rna_development_data_v1",
        parent=str(root),
        parent_report_sha256=sha256_file(root / "report.json"),
        **audit,
        validation_identity=hashlib.sha256("\n".join(validation.record_id).encode()).hexdigest(),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        scope="development selection only,not new independent finaltest;parent models previously trained on these identities;new runs require fresh initialization",
    )
    write_json(out / "report.json", report)
    return report


def checked_data(data):
    root = workspace_path(data, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_development_data_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("development data/runtime changed")
    for name, sha in report["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("development data artifact changed")
    return root, report


def learning_rate(epoch):
    if not 1 <= epoch <= 30:
        raise ValueError("predeclared thirty-epoch schedule required")
    return (
        0.001
        if epoch <= 3
        else 0.00005 + 0.5 * 0.00095 * (1 + math.cos(math.pi * (epoch - 3) / 27))
    )


def train(config_path, out, *, device="cpu", seconds=100, epoch_budget=30, resume=None):
    config = Experiment.model_validate(read_json(config_path))
    if device not in {"cpu", "cuda:0"} or not 1 <= seconds <= 120 or not 1 <= epoch_budget <= 30:
        raise ValueError("bounded CPU or explicitly selected GPU0 recipe required")
    torch.set_num_threads(2)
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("CUDA0 unavailable")
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.08, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(config.seed)
    root, data = checked_data(config.data)
    if sha256_file(root / "report.json") != config.data_report_sha256:
        raise ValueError("predeclared dataset identity changed")
    out = cache_destination(out, "artifacts")
    t, v = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    y = t.value.to_numpy(float)
    stats = dict(mean=float(y.mean()), scale=max(float(y.std()), 1e-6), fit_split="train")
    x, vx = [frozen.encoder.encode(frame.sequence).to(device) for frame in [t, v]]
    target = torch.tensor((y - stats["mean"]) / stats["scale"], dtype=torch.float32, device=device)
    vy = v.value.to_numpy(float)
    model = network(config.architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    generator = torch.Generator().manual_seed(config.seed)
    spec = dict(
        experiment=config.model_dump(),
        device=device,
        normalization=stats,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
    )
    history = []
    best, best_key, best_epoch = None, None, 0
    if resume:
        checkpoint = workspace_path(resume, "artifacts")
        blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if blob["spec"] != spec or blob["completed_epochs"] >= config.epochs:
            raise ValueError("identical unfinished experiment/device/data required to resume")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        generator.set_state(blob["generator"])
        torch.set_rng_state(blob["cpu_rng"])
        if device == "cuda:0":
            torch.cuda.set_rng_state(blob["cuda_rng"], 0)
        history = blob["history"]
        best = blob["best"]
        best_key = tuple(blob["best_key"])
        best_epoch = blob["best_epoch"]
    start_epoch = len(history)
    out.mkdir(parents=True)
    write_json(out / "experiment.json", config.model_dump())
    started = time.monotonic()
    partial = 0
    for epoch in range(start_epoch + 1, min(config.epochs, start_epoch + epoch_budget) + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch)
        model.train()
        losses = []
        interrupted = False
        for batch in torch.randperm(len(x), generator=generator).split(128):
            if time.monotonic() - started >= seconds:
                interrupted = True
                partial = len(losses)
                break
            idx = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[idx]), target[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite development loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if interrupted:
            break
        p = frozen.outputs(model, vx, stats, device)
        metrics = frozen.metrics(vy, p)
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
            best = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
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
        temp = out / "checkpoint.part"
        torch.save(blob, temp)
        temp.replace(out / "checkpoint.pt")
        write_json(
            out / "progress.json",
            dict(completed_epochs=epoch, best_epoch=best_epoch, best_mae=best_key[0]),
        )
    elapsed = time.monotonic() - started
    if not (out / "checkpoint.pt").exists():
        raise ValueError("no new complete epoch;resume last preserved checkpoint")
    blob = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(blob["best"])
    p = frozen.outputs(model, vx, stats, device)
    torch.save(blob["best"], out / "model.pt")
    write_json(out / "normalization.json", stats)
    pd.DataFrame(dict(record_id=v.record_id, target=vy, prediction=p)).to_parquet(
        out / "validation_predictions.parquet", index=False
    )
    report = dict(
        schema="minimol_rna_development_model_v1",
        status="COMPLETED_DEVELOPMENT" if len(history) == config.epochs else "INCOMPLETE_BUDGET",
        architecture=config.architecture,
        parameters=sum(p.numel() for p in model.parameters()),
        epochs=config.epochs,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        history=history,
        validation=frozen.metrics(vy, p),
        train_rows=len(t),
        validation_rows=len(v),
        validation_identity=data["validation_identity"],
        data=str(root),
        data_report_sha256=config.data_report_sha256,
        seed=config.seed,
        device=device,
        fresh_initialization=not bool(resume),
        resumed_from=str(resume) if resume else None,
        partial_epoch_batches_discarded=partial,
        training_seconds=elapsed,
        outer_test_labels_parsed=False,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        publication=False,
        scope="one seed;development selects checkpoints/architectures;no independenttest or SOTA claim",
    )
    write_json(out / "report.json", report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_development_model_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("development model runtime changed")
    for name, sha in report["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("development model artifact changed")
    model = network(report["architecture"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), report


def predict(run, records):
    if not records:
        raise ValueError("nonempty RNA inputs required")
    for row in records:
        if any(
            row.get(k) != value
            for k, value in dict(
                assay_id="GSM3130435|HEK293T|eGFP|unmodified_U",
                cell="HEK293T",
                chemistry="unmodified_U",
                reporter="eGFP",
            ).items()
        ):
            raise ValueError("explicit matched replicate1 assay/cell/chemistry/reporter required")
    model, stats, _ = runtime(run)
    p = frozen.outputs(model, frozen.encoder.encode([r["sequence"] for r in records]), stats, "cpu")
    return [
        dict(
            id=str(row.get("id", i)),
            prediction=float(value),
            units="ribosomes_per_mRNA",
            kind="model_prediction_not_measurement",
        )
        for i, (row, value) in enumerate(zip(records, p, strict=True))
    ]


def verify(run):
    model, stats, report = runtime(run)
    root, data = checked_data(report["data"])
    if (
        sha256_file(root / "report.json") != report["data_report_sha256"]
        or data["validation_identity"] != report["validation_identity"]
    ):
        raise ValueError("development data identity differs")
    v = pd.read_parquet(root / "validation.parquet")
    p = frozen.outputs(model, frozen.encoder.encode(v.sequence), stats, "cpu")
    saved = pd.read_parquet(Path(run) / "validation_predictions.parquet")
    # CPU replays of a CUDA convolution may differ at float32 roundoff.
    difference = float(np.max(np.abs(p - saved.prediction.to_numpy(float))))
    if (
        not np.array_equal(saved.record_id, v.record_id)
        or not np.array_equal(saved.target, v.value)
        or difference > 1e-5
    ):
        raise ValueError("development native reload differs")
    if (
        frozen.metrics(v.value.to_numpy(float), saved.prediction.to_numpy(float))
        != report["validation"]
    ):
        raise ValueError("development metrics differ")
    card = read_json(Path(run) / "experiment.json")
    if (
        report["completed_epochs"] > card["epochs"]
        or report["best_epoch"] > report["completed_epochs"]
    ):
        raise ValueError("development epoch accounting differs")
    return dict(
        status="VERIFIED_DEVELOPMENT_NATIVE",
        rows=len(v),
        max_absolute_difference=difference,
        complete=report["completed_epochs"] == card["epochs"],
    )


def summarize(config, out):
    config = read_json(config)
    expected = [("minimol40k", 3), ("minimol40k", 30), ("gated37k", 30), ("optimus_style", 30)]
    if (
        config.get("schema") != "minimol_rna_development_comparison_v1"
        or len(config["models"]) != 4
    ):
        raise ValueError("four predeclared runs required")
    reports = []
    saved = []
    for path in config["models"]:
        verify(path)
        report = read_json(Path(path) / "report.json")
        if report["status"] != "COMPLETED_DEVELOPMENT":
            raise ValueError("all fixed budgets must finish")
        reports.append(report)
        saved.append(pd.read_parquet(Path(path) / "validation_predictions.parquet"))
    if [(r["architecture"], r["epochs"]) for r in reports] != expected or len(
        {r["data_report_sha256"] for r in reports}
    ) != 1:
        raise ValueError("same data and fixed architecture/budget matrix required")
    if any(
        not np.array_equal(frame.record_id, saved[0].record_id)
        or not np.array_equal(frame.target, saved[0].target)
        for frame in saved
    ):
        raise ValueError("exact matched development predictions required")
    pairs = {}
    for name, a, b in [
        ("long40k_vs_short40k", 1, 0),
        ("gated37k_vs_long40k", 2, 1),
        ("long40k_vs_reference", 1, 3),
        ("gated37k_vs_reference", 2, 3),
    ]:
        x, y = saved[a], saved[b]
        d = bootstrap_delta(
            abs(x.target - x.prediction).to_numpy(),
            abs(y.target - y.prediction).to_numpy(),
            x.record_id.to_numpy(),
            11,
        )
        d["candidate_minus_reference"] = d.pop("candidate_minus_constant")
        d["relative_mae_gain"] = (
            1 - reports[a]["validation"]["mae"] / reports[b]["validation"]["mae"]
        )
        pairs[name] = d
    normalizations = [read_json(Path(path) / "normalization.json") for path in config["models"]]
    if any(stats != normalizations[0] for stats in normalizations):
        raise ValueError("same train-only target normalization required")
    winner = min([1, 2], key=lambda i: (reports[i]["validation"]["mae"], reports[i]["parameters"]))
    prefix = [
        {k: row[k] for k in ["epoch", "learning_rate", "train_loss", "validation"]}
        for row in reports[1]["history"][:3]
    ]
    result = dict(
        schema="minimol_rna_development_summary_v1",
        models=config["models"],
        reports_sha256=[sha256_file(Path(p) / "report.json") for p in config["models"]],
        runs=[
            {
                k: r[k]
                for k in [
                    "architecture",
                    "parameters",
                    "epochs",
                    "completed_epochs",
                    "best_epoch",
                    "validation",
                    "train_rows",
                    "validation_rows",
                ]
            }
            for r in reports
        ],
        paired=pairs,
        selected_compact_model=config["models"][winner],
        selected_architecture=reports[winner]["architecture"],
        short_long_prefix_identical=prefix == reports[0]["history"],
        outer_test_labels_parsed=False,
        selection_used_validation=True,
        independent_test=False,
        publication=False,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        scope="descriptive development comparison after checkpoint/architecture selection;intervals not independent confirmation",
    )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("config")
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--epoch-budget", type=int, default=30)
    p.add_argument("--resume")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify")
    p.add_argument("run")
    p = sub.add_parser("summarize")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.run, args.out)
        elif args.command == "train":
            result = train(
                args.config,
                args.out,
                device=args.device,
                seconds=args.seconds,
                epoch_budget=args.epoch_budget,
                resume=args.resume,
            )
        elif args.command == "verify":
            result = verify(args.run)
        else:
            result = summarize(args.config, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-development: {error}\n")


if __name__ == "__main__":
    main()
