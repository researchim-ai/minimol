"""Fixed-seed confirmation of frozen RNA development architectures and update recipe."""

import argparse
import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from minimol import research_rna_development as baseline
from minimol import research_rna_rank as frozen
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

# Shared frozen numerics; the update loop below is an independent versioned copy.
network = baseline.network
checked_data = baseline.checked_data
learning_rate = baseline.learning_rate


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_confirmation_experiment_v1"] = (
        "minimol_rna_confirmation_experiment_v1"
    )
    data: str
    data_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    architecture: Literal["gated37k", "optimus_style"]
    epochs: Literal[30] = 30
    seed: Literal[11, 29, 47]
    base: str
    base_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def dependencies():
    return baseline.dependencies() | {"development_runtime": sha256_file(baseline.__file__)}


def preflight(config_path):
    config = Experiment.model_validate(read_json(config_path))
    base = workspace_path(config.base, "artifacts")
    if sha256_file(base / "report.json") != config.base_report_sha256:
        raise ValueError("frozen seed11 report changed")
    _, stats, report = baseline.runtime(base)
    if (
        report["seed"] != 11
        or report["epochs"] != 30
        or report["completed_epochs"] != 30
        or report["status"] != "COMPLETED_DEVELOPMENT"
        or report["architecture"] != config.architecture
        or report["data_report_sha256"] != config.data_report_sha256
        or workspace_path(config.data, "artifacts") != Path(report["data"])
    ):
        raise ValueError("same complete seed11 architecture/recipe/data required")
    return config


def train(config_path, out, *, device="cpu", seconds=100, epoch_budget=30, resume=None):
    config = preflight(config_path)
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
    if stats != read_json(Path(config.base) / "normalization.json"):
        raise ValueError("same TRAIN-only normalization required")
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
        schema="minimol_rna_confirmation_model_v1",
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
        base=config.base,
        base_report_sha256=config.base_report_sha256,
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
        scope="fixed additional seed,same development/checkpoint selection;no independenttest or best-seed promotion",
    )
    write_json(out / "report.json", report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_confirmation_model_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("confirmation model runtime changed")
    for name, sha in report["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("confirmation model artifact changed")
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
    config = preflight(Path(run) / "experiment.json")
    if report["base_report_sha256"] != config.base_report_sha256:
        raise ValueError("seed reference identity differs")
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
        status="VERIFIED_CONFIRMATION_NATIVE",
        rows=len(v),
        max_absolute_difference=difference,
        complete=report["completed_epochs"] == card["epochs"],
    )


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_rna_confirmation_protocol_v1"]
    seeds: tuple[Literal[11], Literal[29], Literal[47]] = (11, 29, 47)
    gated_base: str
    gated_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_base: str
    reference_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    new_fresh_fits: Literal[4] = 4
    original_seed11_reused: Literal[True] = True
    automatic_sweep: Literal[False] = False
    independent_test: Literal[False] = False
    test_labels_access: Literal[False] = False
    publication: Literal[False] = False


def statistics(reports):
    result = {}
    for key in ["mae", "rmse", "spearman", "pearson_r2", "coefficient_of_determination"]:
        values = [r["validation"][key] for r in reports]
        defined = all(value is not None and np.isfinite(value) for value in values)
        result[key] = dict(
            values=values,
            mean=float(np.mean(values)) if defined else None,
            sample_std=float(np.std(values, ddof=1)) if defined else None,
            defined_seeds=int(sum(v is not None and np.isfinite(v) for v in values)),
        )
    return result


def summarize(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_rna_confirmation_collection_v1" or set(
        config["models"]
    ) != {"gated37k", "optimus_style"}:
        raise ValueError("fixed two-family confirmation collection required")
    protocol_path = workspace_path(config["protocol"], "configs")
    protocol = Protocol.model_validate_json(protocol_path.read_text())
    bases = {
        "gated37k": (protocol.gated_base, protocol.gated_report_sha256),
        "optimus_style": (protocol.reference_base, protocol.reference_report_sha256),
    }
    families = {}
    frames = {}
    reports_by_family = {}
    normalizations = []
    for family, paths in config["models"].items():
        base, sha = bases[family]
        if (
            len(paths) != 3
            or workspace_path(paths[0], "artifacts") != workspace_path(base, "artifacts")
            or sha256_file(Path(base) / "report.json") != sha
        ):
            raise ValueError("original frozen seed11 must be reused")
        reports = []
        predictions = []
        for index, path in enumerate(paths):
            root = workspace_path(path, "artifacts")
            baseline.verify(root) if index == 0 else verify(root)
            report = read_json(root / "report.json")
            if (
                report["seed"] != [11, 29, 47][index]
                or report["architecture"] != family
                or report["epochs"] != 30
                or report["completed_epochs"] != 30
                or report["status"] != "COMPLETED_DEVELOPMENT"
            ):
                raise ValueError("ordered same-architecture complete30epoch seeds required")
            if index and (
                report["base_report_sha256"] != sha
                or workspace_path(report["base"], "artifacts") != workspace_path(base, "artifacts")
            ):
                raise ValueError("additional seed source identity differs")
            reports.append(report)
            predictions.append(pd.read_parquet(root / "validation_predictions.parquet"))
            normalizations.append(read_json(root / "normalization.json"))
        families[family] = dict(
            models=[str(workspace_path(p, "artifacts")) for p in paths],
            report_sha256=[sha256_file(Path(p) / "report.json") for p in paths],
            statistics=statistics(reports),
            parameters=reports[0]["parameters"],
        )
        reports_by_family[family] = reports
        frames[family] = predictions
    all_reports = [r for values in reports_by_family.values() for r in values]
    if (
        len({r["data_report_sha256"] for r in all_reports}) != 1
        or len({r["device"] for r in all_reports}) != 1
        or any(n != normalizations[0] for n in normalizations)
    ):
        raise ValueError("identical data/device/train normalization required")
    first = frames["gated37k"][0]
    for frame in [p for values in frames.values() for p in values]:
        if not np.array_equal(frame.record_id, first.record_id) or not np.array_equal(
            frame.target, first.target
        ):
            raise ValueError("matched validation identities/targets required")
    losses = {
        family: np.stack([abs(p.target - p.prediction).to_numpy(float) for p in values])
        for family, values in frames.items()
    }
    paired = bootstrap_delta(
        losses["gated37k"].mean(0), losses["optimus_style"].mean(0), first.record_id.to_numpy(), 11
    )
    paired["candidate_minus_reference"] = paired.pop("candidate_minus_constant")
    gm = families["gated37k"]["statistics"]["mae"]["mean"]
    rm = families["optimus_style"]["statistics"]["mae"]["mean"]
    pairs = []
    for i, seed in enumerate([11, 29, 47]):
        a = reports_by_family["gated37k"][i]["validation"]
        b = reports_by_family["optimus_style"][i]["validation"]
        pairs.append(dict(seed=seed, gated=a, reference=b, mae_gain=1 - a["mae"] / b["mae"]))
    result = dict(
        schema="minimol_rna_confirmation_summary_v1",
        status="COMPLETED_FIXED_SEED_CONFIRMATION",
        seeds=[11, 29, 47],
        families=families,
        by_seed=pairs,
        relative_mean_mae_gain=1 - gm / rm,
        paired_mean_seed_absolute_error=paired,
        all_pairs_lower_mae=all(p["gated"]["mae"] < p["reference"]["mae"] for p in pairs),
        all_pairs_lower_rmse=all(p["gated"]["rmse"] < p["reference"]["rmse"] for p in pairs),
        all_pairs_higher_spearman=(
            all(p["gated"]["spearman"] > p["reference"]["spearman"] for p in pairs)
            if all(
                p["gated"]["spearman"] is not None and p["reference"]["spearman"] is not None
                for p in pairs
            )
            else None
        ),
        protocol_sha256=sha256_file(protocol_path),
        protocol_identity=digest(protocol.model_dump(mode="json")),
        new_fresh_fits=4,
        seed11_refit=False,
        default_seed=11,
        best_seed_selected=False,
        ensemble=False,
        validation_checkpoint_selection=True,
        independent_test=False,
        publication=False,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        scope="same previously selected development,three fixed initializations;std is seedvariation,bootstrap conditional on models/sequence groups;not independenttest,originalOptimusweights orSOTA",
    )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", protocol.model_dump(mode="json"))
    write_json(out / "report.json", result)
    write_json(
        out / "series_card.json",
        dict(
            schema="minimol_rna_confirmation_card_v1",
            report_sha256=sha256_file(out / "report.json"),
            seeds=[11, 29, 47],
            relative_mean_mae_gain=result["relative_mean_mae_gain"],
            all_pairs_lower_mae=result["all_pairs_lower_mae"],
            default_seed=11,
            best_seed_selected=False,
            ensemble=False,
            independent_test=False,
            scope=result["scope"],
        ),
    )
    return result


def verify_summary(run):
    root = Path(run).resolve()
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_confirmation_summary_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("confirmation summary runtime changed")
    protocol = Protocol.model_validate_json((root / "protocol.json").read_text())
    if digest(protocol.model_dump(mode="json")) != report["protocol_identity"]:
        raise ValueError("confirmation protocol changed")
    original = []
    for family, entry in report["families"].items():
        records = []
        for index, (path, sha) in enumerate(
            zip(entry["models"], entry["report_sha256"], strict=True)
        ):
            if sha256_file(Path(path) / "report.json") != sha:
                raise ValueError("frozen confirmation report changed")
            baseline.verify(path) if index == 0 else verify(path)
            records.append(read_json(Path(path) / "report.json"))
        if [r["seed"] for r in records] != [11, 29, 47] or statistics(records) != entry[
            "statistics"
        ]:
            raise ValueError("confirmation seed statistics changed")
        expected = (
            protocol.gated_report_sha256
            if family == "gated37k"
            else protocol.reference_report_sha256
        )
        if entry["report_sha256"][0] != expected:
            raise ValueError("confirmation seed11 identity differs")
        original.append(records)
    card = read_json(root / "series_card.json")
    if (
        card["report_sha256"] != sha256_file(root / "report.json")
        or card["relative_mean_mae_gain"] != report["relative_mean_mae_gain"]
    ):
        raise ValueError("confirmation card changed")
    # Recompute aggregate error and the conditional bootstrap from saved predictions.
    frames = {
        family: [
            pd.read_parquet(Path(p) / "validation_predictions.parquet") for p in item["models"]
        ]
        for family, item in report["families"].items()
    }
    a = np.stack([abs(p.target - p.prediction).to_numpy(float) for p in frames["gated37k"]]).mean(0)
    b = np.stack(
        [abs(p.target - p.prediction).to_numpy(float) for p in frames["optimus_style"]]
    ).mean(0)
    paired = bootstrap_delta(a, b, frames["gated37k"][0].record_id.to_numpy(), 11)
    paired["candidate_minus_reference"] = paired.pop("candidate_minus_constant")
    mean_gain = (
        1
        - report["families"]["gated37k"]["statistics"]["mae"]["mean"]
        / report["families"]["optimus_style"]["statistics"]["mae"]["mean"]
    )
    if (
        paired != report["paired_mean_seed_absolute_error"]
        or mean_gain != report["relative_mean_mae_gain"]
    ):
        raise ValueError("confirmation paired aggregate changed")
    return dict(status="VERIFIED_SIX_MODELS_AND_SEED_AGGREGATES", seeds=3, models=6, rows=len(a))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("config")
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--epoch-budget", type=int, default=30)
    p.add_argument("--resume")
    p.add_argument("--out", required=True)
    for name in ["verify", "verify-summary"]:
        p = sub.add_parser(name)
        p.add_argument("run")
    p = sub.add_parser("summarize")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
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
        elif args.command == "verify-summary":
            result = verify_summary(args.run)
        else:
            result = summarize(args.config, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-confirmation: {error}\n")


if __name__ == "__main__":
    main()
