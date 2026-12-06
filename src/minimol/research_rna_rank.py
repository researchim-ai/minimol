"""Fresh matched rank-split RNA benchmark; author-style, not certified author IDs."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch import nn

from minimol import research_rna_encoder as encoder
from minimol import research_rna_transfer as source
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.learning import bootstrap_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


class OptimusStyle(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(
            nn.ZeroPad1d((3, 4)),
            nn.Conv1d(4, 120, 8),
            nn.ReLU(),
            nn.ZeroPad1d((3, 4)),
            nn.Conv1d(120, 120, 8),
            nn.ReLU(),
            nn.ZeroPad1d((3, 4)),
            nn.Conv1d(120, 120, 8),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(6000, 40), nn.ReLU(), nn.Dropout(0.2), nn.Linear(40, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (4, 50):
            raise ValueError("exact batch,4,50 required")
        return self.head(self.convs(x).transpose(1, 2).reshape(len(x), 6000)).squeeze(1)


def network(name):
    if name not in {"minimol40k", "optimus_style"}:
        raise ValueError("fixed comparison architecture required")
    model = encoder.Encoder() if name == "minimol40k" else OptimusStyle()
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return model


def dependencies():
    return {
        "encoder": sha256_file(encoder.__file__),
        "source": sha256_file(source.__file__),
        "metrics": sha256_file(encoder.reference_runtime.__file__),
    }


def rank_frames(raw, *, top=280000, test_rows=20000):
    if not {"utr", "total_reads", "rl"} <= set(raw) or not 1 <= test_rows < top <= len(raw):
        raise ValueError("complete original ranked cohort required")
    frame = raw[["utr", "total_reads", "rl"]].copy().reset_index(drop=True)
    frame["source_row"] = np.arange(len(frame))
    reads = pd.to_numeric(frame.total_reads, errors="coerce")
    if not np.isfinite(reads).all() or (reads < 0).any():
        raise ValueError("finite nonnegative read counts required")
    frame["total_reads"] = reads
    frame = frame.sort_values(
        ["total_reads", "source_row"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    audit = {}
    for boundary in [test_rows, top]:
        value = frame.total_reads.iloc[boundary - 1]
        locations = np.flatnonzero(frame.total_reads.to_numpy() == value)
        audit[str(boundary)] = dict(
            reads=float(value),
            first_rank_zero_based=int(locations[0]),
            last_rank_zero_based=int(locations[-1]),
            straddles_boundary=bool(locations[0] < boundary <= locations[-1]),
        )
    frame = frame.iloc[:top].copy()
    frame["value"] = pd.to_numeric(frame.rl, errors="coerce")
    if (
        not frame.utr.astype(str).str.fullmatch("[ACGT]{50}").all()
        or not np.isfinite(frame.value).all()
        or frame.utr.duplicated().any()
    ):
        raise ValueError(
            "unique exact50nt and finite MRL required;do not silently alter author cohort"
        )
    import hashlib

    frame["sequence"] = frame.utr
    frame["record_id"] = frame.sequence.map(
        lambda s: "GSM3130435:rna:" + hashlib.sha256(s.encode()).hexdigest()
    )
    return (
        frame.iloc[test_rows:].reset_index(drop=True),
        frame.iloc[:test_rows].reset_index(drop=True),
        audit,
    )


def prepare(out):
    payload = workspace_path("data/raw/rna_transfer_v1/GSM3130435_egfp_unmod_1.csv.gz", "data/raw")
    if sha256_file(payload) != source.PAYLOAD_SHA:
        raise ValueError("pinned original RNA source changed")
    out = cache_destination(out, "artifacts")
    train, test, ties = rank_frames(pd.read_csv(payload, usecols=["utr", "total_reads", "rl"]))
    out.mkdir(parents=True)
    columns = ["record_id", "source_row", "sequence", "total_reads", "value"]
    train[columns].to_parquet(out / "train.parquet", index=False)
    test[[x for x in columns if x != "value"]].to_parquet(out / "test_inputs.parquet", index=False)
    test[["record_id", "value"]].to_parquet(out / "test_labels.parquet", index=False)
    report = dict(
        schema="minimol_rna_rank_data_v1",
        train_rows=len(train),
        test_rows=len(test),
        source_sha256=source.PAYLOAD_SHA,
        tie_boundaries=ties,
        tie_break="read_depth descending,original CSV row ascending",
        certified_author_ids=False,
        validation_rows=0,
        selection="fixed3epochs,finalcheckpoint;no validation or test selection",
        source_wide_outcome_qc=True,
        rights="LOCAL_USE;no data/model release approval",
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        scope="author-style top280k/ranktop20ktest;CSVvsunpublishedPKL identity and tie ordering unresolved;not official benchmark certification",
    )
    write_json(out / "report.json", report)
    return report


def checked_data(data):
    root = workspace_path(data, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_rank_data_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("rank data/runtime changed")
    for name, sha in report["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("rank cohort artifact changed")
    return root, report


def outputs(model, x, stats, device):
    model.eval()
    with torch.no_grad():
        return (
            np.concatenate(
                [model(chunk.to(device)).cpu().numpy() for chunk in x.split(1024)]
            ).astype(float)
            * stats["scale"]
            + stats["mean"]
        )


def train(
    data, architecture, out, *, device="cpu", resume=None, epochs=3, seconds=100, epoch_budget=3
):
    if (
        device not in {"cpu", "cuda:0"}
        or not 1 <= epochs <= 3
        or not 1 <= seconds <= 120
        or not 1 <= epoch_budget <= 3
    ):
        raise ValueError("bounded CPU or GPU0 recipe required")
    torch.set_num_threads(2)
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("CUDA0 unavailable")
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.08, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(11)
    root, manifest = checked_data(data)
    out = cache_destination(out, "artifacts")
    # Never parse test inputs/labels in the trainer, even for checkpoint selection.
    frame = pd.read_parquet(root / "train.parquet")
    y = frame.value.to_numpy(float)
    stats = dict(mean=float(y.mean()), scale=max(float(y.std()), 1e-6), fit_split="train")
    x = encoder.encode(frame.sequence).to(device)
    target = torch.tensor((y - stats["mean"]) / stats["scale"], dtype=torch.float32, device=device)
    model = network(architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    generator = torch.Generator().manual_seed(11)
    history = []
    start_epoch = 0
    spec = dict(
        data=str(root),
        data_report_sha256=sha256_file(root / "report.json"),
        architecture=architecture,
        device=device,
        epochs=epochs,
        seed=11,
        batch_size=128,
        loss="MSE on train-standardized MRL",
        normalization=stats,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
    )
    if resume:
        checkpoint = workspace_path(resume, "artifacts")
        blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if blob["spec"] != spec or blob["completed_epochs"] >= epochs:
            raise ValueError("identical unfinished recipe/data/device required to resume")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        generator.set_state(blob["generator"])
        torch.set_rng_state(blob["cpu_rng"])
        if device == "cuda:0":
            torch.cuda.set_rng_state(blob["cuda_rng"], 0)
        start_epoch = blob["completed_epochs"]
        history = blob["history"]
    out.mkdir(parents=True)
    write_json(out / "experiment.json", spec)
    started = time.monotonic()
    discarded = 0
    for epoch in range(start_epoch, min(epochs, start_epoch + epoch_budget)):
        model.train()
        epoch_state = copy.deepcopy(model.state_dict())
        losses = []
        for batch in torch.randperm(len(x), generator=generator).split(128):
            if time.monotonic() - started >= seconds:
                discarded = len(losses)
                break
            idx = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[idx]), target[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if discarded or not losses:
            model.load_state_dict(epoch_state)
            break
        history.append(dict(epoch=epoch + 1, loss=float(np.mean(losses))))
        checkpoint = dict(
            spec=spec,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            generator=generator.get_state(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(0) if device == "cuda:0" else None,
            completed_epochs=epoch + 1,
            history=history,
        )
        temp = out / "checkpoint.part"
        torch.save(checkpoint, temp)
        temp.replace(out / "checkpoint.pt")
        write_json(out / "progress.json", dict(completed_epochs=epoch + 1, history=history))
    if not (out / "checkpoint.pt").exists():
        raise ValueError("no new complete epoch;preserved run cannot be scored")
    # Scorable weights always come from the last durable complete epoch.
    blob = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(blob["model"])
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    write_json(out / "normalization.json", stats)
    report = dict(
        schema="minimol_rna_rank_model_v1",
        status="COMPLETED_FIXED_RECIPE" if len(history) == epochs else "INCOMPLETE_BUDGET",
        architecture=architecture,
        parameters=sum(p.numel() for p in model.parameters()),
        data=str(root),
        data_report_sha256=sha256_file(root / "report.json"),
        completed_epochs=len(history),
        history=history,
        training_seconds=time.monotonic() - started,
        discarded_partial_epoch_batches=discarded,
        seed=11,
        device=device,
        fresh_initialization=not bool(resume),
        resumed_from=str(resume) if resume else None,
        test_labels_read=False,
        publication=False,
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        scope="single seed,matched3epochs/train/AdamMSE;independent PyTorch architecture reproduction,not original pretrained model or exact Keras numerical reproduction",
    )
    write_json(out / "report.json", report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_rank_model_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["dependencies"] != dependencies()
    ):
        raise ValueError("rank model runtime changed")
    for name, sha in report["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("rank model artifact changed")
    model = network(report["architecture"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), report


def predict(run, records):
    if not records:
        raise ValueError("nonempty RNA inputs required")
    expected = dict(
        assay_id="GSM3130435|HEK293T|eGFP|unmodified_U",
        cell="HEK293T",
        chemistry="unmodified_U",
        reporter="eGFP",
    )
    for row in records:
        if any(row.get(k) != value for k, value in expected.items()):
            raise ValueError("explicit matched replicate1 assay/cell/chemistry/reporter required")
    model, stats, _ = runtime(run)
    p = outputs(model, encoder.encode([r["sequence"] for r in records]), stats, "cpu")
    return [
        dict(
            id=str(row.get("id", i)),
            prediction=float(value),
            units="ribosomes_per_mRNA",
            kind="model_prediction_not_measurement",
        )
        for i, (row, value) in enumerate(zip(records, p, strict=True))
    ]


def freeze(models, out):
    if len(models) != 2:
        raise ValueError("two completed architecture runs required")
    reports = [runtime(p)[2] for p in models]
    if (
        [r["architecture"] for r in reports] != ["minimol40k", "optimus_style"]
        or any(r["completed_epochs"] != 3 for r in reports)
        or reports[0]["data_report_sha256"] != reports[1]["data_report_sha256"]
    ):
        raise ValueError("matched complete three-epoch comparison required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = dict(
        schema="minimol_rna_rank_lock_v1",
        models=[str(Path(p).resolve()) for p in models],
        report_sha256=[sha256_file(Path(p) / "report.json") for p in models],
        data=reports[0]["data"],
        data_report_sha256=reports[0]["data_report_sha256"],
        code_sha256=sha256_file(__file__),
        test_labels_read=False,
        primary="pairedMAE,minimum2%gainandCIupper<0;one seed;no tuning",
        publication=False,
    )
    write_json(out / "lock.json", result)
    return result


def metrics(y, p):
    result = encoder.reference_runtime.metrics(y, p)
    result["pearson_r2"] = float(pearsonr(y, p).statistic ** 2) if np.ptp(y) and np.ptp(p) else None
    result["coefficient_of_determination"] = (
        float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)) if np.ptp(y) else None
    )
    return result


def evaluate(lock, out):
    torch.set_num_threads(2)
    lock_path = Path(lock).resolve()
    lock = read_json(lock_path / "lock.json")
    if lock["schema"] != "minimol_rna_rank_lock_v1" or lock["code_sha256"] != sha256_file(__file__):
        raise ValueError("rank lock changed")
    root, _ = checked_data(lock["data"])
    if sha256_file(root / "report.json") != lock["data_report_sha256"]:
        raise ValueError("rank data changed")
    predictions = []
    inputs = pd.read_parquet(root / "test_inputs.parquet")
    x = encoder.encode(inputs.sequence)
    # Generate predictions with frozen train-only scalers before opening labels.
    for path, sha in zip(lock["models"], lock["report_sha256"], strict=True):
        if sha256_file(Path(path) / "report.json") != sha:
            raise ValueError("frozen model report changed")
        model, stats, _ = runtime(path)
        predictions.append(outputs(model, x, stats, "cpu"))
    labels = pd.read_parquet(root / "test_labels.parquet")
    if not np.array_equal(inputs.record_id, labels.record_id):
        raise ValueError("test identities misaligned")
    y = labels.value.to_numpy(float)
    delta = bootstrap_delta(
        abs(y - predictions[0]), abs(y - predictions[1]), inputs.record_id.to_numpy(), 11
    )
    delta["candidate_minus_reference"] = delta.pop("candidate_minus_constant")
    scores = {
        name: metrics(y, p)
        for name, p in zip(["minimol40k", "optimus_style"], predictions, strict=True)
    }
    gain = 1 - scores["minimol40k"]["mae"] / scores["optimus_style"]["mae"]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    pd.DataFrame(
        dict(
            record_id=inputs.record_id,
            target=y,
            minimol40k=predictions[0],
            optimus_style=predictions[1],
        )
    ).to_parquet(out / "predictions.parquet", index=False)
    report = dict(
        schema="minimol_rna_rank_evaluation_v1",
        lock_path=str(lock_path),
        lock_sha256=sha256_file(lock_path / "lock.json"),
        metrics=scores,
        paired_mae=delta,
        relative_mae_gain=gain,
        primary_success=gain >= 0.02 and delta["descriptive_CI95"][1] < 0,
        test_rows=len(y),
        test_labels_read=True,
        certified_author_ids=False,
        publication=False,
        code_sha256=sha256_file(__file__),
        files={"predictions.parquet": sha256_file(out / "predictions.parquet")},
        scope="one seed,author-style deterministicrank benchmark,train-only scaler;not originalweights/officialtestIDs or SOTA",
    )
    write_json(out / "report.json", report)
    return report


def freeze_config(config, out):
    config = read_json(config)
    if config.get("schema") != "minimol_rna_rank_comparison_v1" or len(config["models"]) != 2:
        raise ValueError("fixed two-model comparison config required")
    return freeze([workspace_path(p, "artifacts") for p in config["models"]], out)


def verify(run):
    root = Path(run).resolve()
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_rna_rank_evaluation_v1" or report[
        "code_sha256"
    ] != sha256_file(__file__):
        raise ValueError("rank evaluation code changed")
    if sha256_file(Path(report["lock_path"]) / "lock.json") != report["lock_sha256"]:
        raise ValueError("rank frozen lock changed")
    lock = read_json(Path(report["lock_path"]) / "lock.json")
    data, _ = checked_data(lock["data"])
    if sha256_file(data / "report.json") != lock["data_report_sha256"]:
        raise ValueError("rank evaluation data changed")
    for path, sha in zip(lock["models"], lock["report_sha256"], strict=True):
        if sha256_file(Path(path) / "report.json") != sha:
            raise ValueError("rank frozen report changed")
        runtime(path)
    for name, sha in report["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != sha:
            raise ValueError("rank predictions artifact changed")
    saved = pd.read_parquet(root / "predictions.parquet")
    labels = pd.read_parquet(data / "test_labels.parquet")
    if not np.array_equal(saved.record_id, labels.record_id) or not np.array_equal(
        saved.target, labels.value
    ):
        raise ValueError("rank evaluation IDs/targets differ")
    y = saved.target.to_numpy(float)
    scores = {
        name: metrics(y, saved[name].to_numpy(float)) for name in ["minimol40k", "optimus_style"]
    }
    delta = bootstrap_delta(
        abs(y - saved.minimol40k.to_numpy(float)),
        abs(y - saved.optimus_style.to_numpy(float)),
        saved.record_id.to_numpy(),
        11,
    )
    delta["candidate_minus_reference"] = delta.pop("candidate_minus_constant")
    gain = 1 - scores["minimol40k"]["mae"] / scores["optimus_style"]["mae"]
    if (
        report["metrics"] != scores
        or report["paired_mae"] != delta
        or report["relative_mae_gain"] != gain
        or report["primary_success"] != (gain >= 0.02 and delta["descriptive_CI95"][1] < 0)
    ):
        raise ValueError("rank recomputed metrics differ")
    return dict(
        status="VERIFIED_RANK_MODELS_AND_METRICS",
        rows=len(saved),
        primary_success=report["primary_success"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("data")
    p.add_argument("--architecture", choices=["minimol40k", "optimus_style"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--resume")
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--epoch-budget", type=int, default=3)
    p.add_argument("--out", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--models", nargs=2, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p = sub.add_parser("freeze-config")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify")
    p.add_argument("run")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.out)
        elif args.command == "train":
            result = train(
                args.data,
                args.architecture,
                args.out,
                device=args.device,
                resume=args.resume,
                seconds=args.seconds,
                epoch_budget=args.epoch_budget,
            )
        elif args.command == "freeze":
            result = freeze(args.models, args.out)
        elif args.command == "freeze-config":
            result = freeze_config(args.config, args.out)
        elif args.command == "verify":
            result = verify(args.run)
        else:
            result = evaluate(args.run, args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-rank: {error}\n")


if __name__ == "__main__":
    main()
