"""Measured single-protein GB1 pilot with blocked contexts and a sealed assessment."""

import argparse
import itertools
import json
import re
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn

from minimol.hub.core import cache_destination, digest, environment, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

ASSAY = "SPG1_STRSG_Wu_2016"
AA = "ACDEFGHIKLMNPQRSTVWY"
SEEDS = [11, 29, 47]


def codes(variants):
    if not len(variants) or any(
        not isinstance(s, str) or len(s) != 4 or set(s) - set(AA) for s in variants
    ):
        raise ValueError("four canonical amino acids at the reviewed GB1 sites required")
    return np.array([[AA.index(c) for c in s] for s in variants], dtype=np.int64)


def features(variants, *, pairs=False):
    c = codes(variants)
    columns = [c[:, j] + j * 20 for j in range(4)]
    if pairs:
        columns += [
            80 + k * 400 + c[:, i] * 20 + c[:, j]
            for k, (i, j) in enumerate(itertools.combinations(range(4), 2))
        ]
    indices = np.stack(columns, axis=1).reshape(-1)
    rows = np.repeat(np.arange(len(c)), len(columns))
    return sparse.csr_matrix(
        (np.ones(len(indices), np.float32), (rows, indices)), shape=(len(c), 2480 if pairs else 80)
    )


def split(group):
    bucket = int(digest({"protocol": "gb1_context_v1", "amino_acids_40_41": group})[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def prepare(source, out):
    source = workspace_path(source, "data/raw")
    src = read_json(source / "report.json")
    if (
        src.get("schema") != "minimol_gb1_source_v1"
        or src["assay_id"] != ASSAY
        or src["rights"] != "LOCAL_USE"
    ):
        raise ValueError("reviewed pinned GB1 source required")
    if sha256_file(source / "assay.parquet") != src["retained_sha256"]:
        raise ValueError("assay source changed")
    frame = pd.read_parquet(source / "assay.parquet")
    if set(frame.DMS_id) != {ASSAY} or frame.target_seq.nunique() != 1:
        raise ValueError("one explicit assay/reference required")
    reference = frame.target_seq.iloc[0]
    if set(reference) - set(AA) or not np.isfinite(frame.DMS_score).all():
        raise ValueError("canonical reference and finite original scores required;no imputation")
    sequences = []
    changed = set()
    for r in frame.itertuples():
        sequence = list(reference)
        seen = set()
        for item in r.mutant.split(":"):
            match = re.fullmatch(r"([A-Z])([1-9][0-9]*)([A-Z])", item)
            if match is None:
                raise ValueError("strict substitution notation required")
            original, position, alternate = match.groups()
            position = int(position) - 1
            if (
                position in seen
                or alternate not in AA
                or not 0 <= position < len(reference)
                or reference[position] != original
            ):
                raise ValueError("mutation/reference mismatch")
            seen.add(position)
            changed.add(position)
            sequence[position] = alternate
        sequence = "".join(sequence)
        if sequence != r.mutated_sequence:
            raise ValueError("reconstructed sequence mismatch;no silent coordinate shift")
        sequences.append(sequence)
    sites = sorted(changed)
    if len(sites) != 4 or "".join(reference[j] for j in sites) != "VDGV":
        raise ValueError("reviewed four-site GB1 mapping required")
    variants = ["".join(s[j] for j in sites) for s in sequences]
    table = pd.DataFrame(dict(amino_acids=variants, value=frame.DMS_score.to_numpy(float)))
    if table.amino_acids.duplicated().any():
        raise ValueError("duplicate variants require explicit repeated-measurement review")
    table["record_id"] = table.amino_acids.map(lambda s: digest({"assay": ASSAY, "variant": s}))
    table["group_id"] = table.amino_acids.str.slice(1, 3)
    table["split"] = table.group_id.map(split)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    counts = {}
    for role in ["train", "validation", "test"]:
        part = (
            table.loc[table.split == role]
            .drop(columns="split")
            .sort_values("record_id")
            .reset_index(drop=True)
        )
        if len(part) < 2 or part.group_id.nunique() < 2 or part.value.nunique() < 2:
            raise ValueError("nontrivial groups and labels required in every role")
        counts[role] = dict(rows=len(part), groups=int(part.group_id.nunique()))
        if role == "test":
            part.drop(columns="value").to_parquet(out / "test_inputs.parquet", index=False)
            part[["record_id", "value"]].to_parquet(out / "test_labels.parquet", index=False)
        else:
            part.to_parquet(out / f"{role}.parquet", index=False)
    shutil.copyfile(__file__, out / "source_snapshot.py")
    report = dict(
        schema="minimol_gb1_data_v1",
        assay_id=ASSAY,
        reference=reference,
        sites_zero_based=sites,
        source_report_sha256=sha256_file(source / "report.json"),
        source=src,
        counts=counts,
        files={p.name: sha256_file(p) for p in out.iterdir()},
        code_sha256=sha256_file(__file__),
        rights="LOCAL_USE",
        split_policy="hash of amino acids at paper sites40/41;all variants sharing that pair stay together",
        scope="one protein;unseen two-site contexts,not protein-family holdout or official ProteinGym CV",
        source_ingestion_label_QC=True,
        imputed_supplement2_used=False,
        publication=False,
    )
    write_json(out / "report.json", report)
    return report


def data(run):
    root = workspace_path(run, "artifacts")
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_gb1_data_v1":
        raise ValueError("GB1 data schema required")
    for name, sha in report["files"].items():
        if Path(name).name != name or sha256_file(root / name) != sha:
            raise ValueError("pinned data changed")
    return root, report


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("finite aligned predictions/targets required")
    rho = (
        float(spearmanr(y, p).statistic)
        if np.unique(y).size > 1 and np.unique(p).size > 1
        else None
    )
    return dict(
        mae=float(abs(y - p).mean()), rmse=float(np.sqrt(np.mean((y - p) ** 2))), spearman=rho
    )


def network():
    return nn.Sequential(
        nn.Linear(80, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 1),
    )


def config(path):
    p = read_json(path)
    expected = dict(
        schema="minimol_gb1_protocol_v1",
        assay_id=ASSAY,
        seeds=SEEDS,
        epochs=60,
        batch=8192,
        lr=0.001,
        weight_decay=0.001,
        patience=12,
        min_epochs=15,
        selection="validation_spearman_then_mae",
        loss="MSE_train_standardized",
        additive_alpha=1.0,
        pairwise_alpha=10.0,
        ensemble_weights=[1 / 3] * 3,
    )
    if any(p.get(k) != v for k, v in expected.items()) or set(p) != set(expected) | {
        "data",
        "data_report_sha256",
    }:
        raise ValueError("fixed preregistered GB1 recipe required")
    root, report = data(p["data"])
    if sha256_file(root / "report.json") != p["data_report_sha256"]:
        raise ValueError("protocol data identity changed")
    return p, root, report


def controls(protocol, out):
    p, root, report = config(protocol)
    train, val = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = {}
    for name, pairs, alpha in [
        ("additive", False, p["additive_alpha"]),
        ("pairwise", True, p["pairwise_alpha"]),
    ]:
        x, vx = features(train.amino_acids, pairs=pairs), features(val.amino_acids, pairs=pairs)
        model = Ridge(alpha=alpha, solver="lsqr", tol=1e-6, max_iter=2000).fit(
            x, train.value.to_numpy(float)
        )
        values = model.predict(vx)
        joblib.dump(model, out / f"{name}.joblib")
        pd.DataFrame(dict(record_id=val.record_id, prediction=values)).to_parquet(
            out / f"{name}_validation.parquet", index=False
        )
        result[name] = dict(parameters=x.shape[1] + 1, validation=metrics(val.value, values))
    result["constant"] = dict(validation=metrics(val.value, np.full(len(val), train.value.mean())))
    r = dict(
        schema="minimol_gb1_controls_v1",
        models=result,
        protocol_sha256=sha256_file(protocol),
        data_report_sha256=sha256_file(root / "report.json"),
        code_sha256=sha256_file(__file__),
        files={
            f"{name}.joblib": sha256_file(out / f"{name}.joblib")
            for name in ["additive", "pairwise"]
        },
        test_labels_read=False,
        scope=report["scope"],
    )
    write_json(out / "report.json", r)
    return r


def setup(device):
    torch.set_num_threads(2)
    if device not in ["cpu", "cuda:0"]:
        raise ValueError("only CPU or explicitly selected GPU0 supported")
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("GPU0 unavailable")
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.08, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def infer(model, x, stats, device="cpu"):
    model.eval()
    with torch.inference_mode():
        values = torch.cat(
            [model(x[i : i + 8192].to(device)).squeeze(1).cpu() for i in range(0, len(x), 8192)]
        )
    return values.numpy().astype(float) * stats["scale"] + stats["mean"]


def train(protocol, out, *, seed=11, device="cpu", seconds=120):
    if seed not in SEEDS or not 1 <= seconds <= 120:
        raise ValueError("fixed seed and bounded budget required")
    setup(device)
    p, root, dr = config(protocol)
    t, v = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    stats = dict(
        mean=float(t.value.mean()),
        scale=max(float(t.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    x = torch.from_numpy(features(t.amino_acids).toarray()).to(device)
    vx = torch.from_numpy(features(v.amino_acids).toarray()).to(device)
    y = torch.tensor(
        (t.value.to_numpy(float) - stats["mean"]) / stats["scale"],
        dtype=torch.float32,
        device=device,
    )
    torch.manual_seed(seed)
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best, best_key, best_epoch, history = None, None, 0, []
    started = time.monotonic()
    partial_steps = 0
    for epoch in range(1, p["epochs"] + 1):
        model.train()
        losses = []
        complete = True
        for batch in torch.randperm(len(t), generator=generator).split(p["batch"]):
            if time.monotonic() - started >= seconds:
                complete = False
                partial_steps = len(losses)
                break
            idx = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[idx]).squeeze(1), y[idx])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        if not complete:
            break
        value = metrics(v.value, infer(model, vx, stats, device))
        key = (-(value["spearman"] if value["spearman"] is not None else -1), value["mae"])
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=value))
        if best_key is None or key < best_key:
            best_key, best_epoch = key, epoch
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        if epoch >= p["min_epochs"] and epoch - best_epoch >= p["patience"]:
            break
    if best is None:
        raise ValueError("no complete epoch;no candidate saved")
    model.load_state_dict(best)
    prediction = infer(model, vx, stats, device)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(best, out / "model.pt")
    write_json(out / "normalization.json", stats)
    pd.DataFrame(dict(record_id=v.record_id, prediction=prediction)).to_parquet(
        out / "validation_predictions.parquet", index=False
    )
    report = dict(
        schema="minimol_gb1_model_v1",
        assay_id=ASSAY,
        seed=seed,
        parameters=sum(w.numel() for w in model.parameters()),
        device=device,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        partial_steps_discarded=partial_steps,
        fit_seconds=time.monotonic() - started,
        history=history,
        validation=metrics(v.value, prediction),
        reference=dr["reference"],
        sites_zero_based=dr["sites_zero_based"],
        protocol_sha256=sha256_file(protocol),
        data_report_sha256=sha256_file(root / "report.json"),
        code_sha256=sha256_file(__file__),
        files={n: sha256_file(out / n) for n in ["model.pt", "normalization.json"]},
        environment=environment(),
        rights="LOCAL_USE",
        test_labels_read=False,
        publication=False,
        scope=dr["scope"],
    )
    write_json(out / "report.json", report)
    return report


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_gb1_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["assay_id"] != ASSAY
    ):
        raise ValueError("GB1 runtime/model identity changed")
    for name in ["model.pt", "normalization.json"]:
        if sha256_file(root / name) != r["files"][name]:
            raise ValueError("GB1 inference payload changed")
    model = network()
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), r


def predict(run, records):
    setup("cpu")
    model, stats, r = runtime(run)
    if not records or any(x.get("assay_id") != ASSAY for x in records):
        raise ValueError("explicit matched GB1 assay required")
    variants = []
    for item in records:
        if ("amino_acids" in item) == ("sequence" in item):
            raise ValueError("exactly one four-site amino_acids or full sequence required")
        if "amino_acids" in item:
            variant = item["amino_acids"]
        else:
            sequence = item["sequence"]
            if not isinstance(sequence, str) or len(sequence) != len(r["reference"]):
                raise ValueError("full reference-length sequence required")
            outside = set(range(len(sequence))) - set(r["sites_zero_based"])
            if any(sequence[j] != r["reference"][j] for j in outside):
                raise ValueError("model supports only the four reviewed variable positions")
            variant = "".join(sequence[j] for j in r["sites_zero_based"])
        variants.append(variant)
    x = torch.from_numpy(features(variants).toarray())
    values = infer(model, x, stats)
    return [
        dict(
            prediction=float(v),
            units="ProteinGym_DMS_score",
            assay_id=ASSAY,
            scope="single-protein experimental-fit estimate;not probability or Kd",
        )
        for v in values
    ]


def evaluate(protocol, runs, baseline, out):
    p, root, dr = config(protocol)
    if len(runs) != 3:
        raise ValueError("all fixed three seeds required,not selected best seed")
    loaded = [runtime(run) for run in runs]
    if [r["seed"] for _, _, r in loaded] != SEEDS or any(
        r["protocol_sha256"] != sha256_file(protocol) for _, _, r in loaded
    ):
        raise ValueError("matched protocol and fixed seed order required")
    baseline = workspace_path(baseline, "artifacts")
    br = read_json(baseline / "report.json")
    if br["code_sha256"] != sha256_file(__file__) or br["protocol_sha256"] != sha256_file(protocol):
        raise ValueError("matched frozen controls required")
    for name, sha in br["files"].items():
        if (
            name not in ["additive.joblib", "pairwise.joblib"]
            or sha256_file(baseline / name) != sha
        ):
            raise ValueError("control payload changed")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(
        out / "lock.json",
        dict(
            schema="minimol_gb1_assessment_lock_v1",
            protocol_sha256=sha256_file(protocol),
            data_report_sha256=sha256_file(root / "report.json"),
            model_reports={str(run): sha256_file(Path(run) / "report.json") for run in runs},
            controls_sha256=sha256_file(baseline / "report.json"),
            code_sha256=sha256_file(__file__),
            weights=p["ensemble_weights"],
        ),
    )
    inputs = pd.read_parquet(root / "test_inputs.parquet")
    x = torch.from_numpy(features(inputs.amino_acids).toarray())
    pred = {f"seed{r['seed']}": infer(model, x, stats) for model, stats, r in loaded}
    pred["ensemble"] = np.mean([pred[f"seed{s}"] for s in SEEDS], axis=0)
    for name in ["additive", "pairwise"]:
        model = joblib.load(baseline / f"{name}.joblib")
        pred[name] = model.predict(features(inputs.amino_acids, pairs=name == "pairwise"))
    pd.DataFrame(dict(record_id=inputs.record_id, **pred)).to_parquet(
        out / "predictions_before_labels.parquet", index=False
    )
    # First assessment-target decode is after every model/control prediction and lock is persisted.
    targets = pd.read_parquet(root / "test_labels.parquet")
    if targets.record_id.tolist() != inputs.record_id.tolist():
        raise ValueError("heldout input/target order changed")
    values = targets.value.to_numpy(float)
    result = {name: metrics(values, guess) for name, guess in pred.items()}
    result["mean_single"] = {
        metric: float(np.mean([result[f"seed{s}"][metric] for s in SEEDS]))
        for metric in ["mae", "rmse", "spearman"]
    }
    delta = {}
    for name in ["additive", "pairwise"]:
        f = pd.DataFrame(
            dict(
                group=inputs.group_id,
                delta=abs(pred["ensemble"] - values) - abs(pred[name] - values),
            )
        )
        sums = f.groupby("group").delta.agg(["sum", "count"]).to_numpy(float)
        rng = np.random.default_rng(20261203)
        selected = rng.integers(len(sums), size=(1000, len(sums)))
        draws = sums[selected, 0].sum(1) / sums[selected, 1].sum(1)
        delta[name] = dict(
            ensemble_minus_control_mae=float(f.delta.mean()),
            cluster_bootstrap_CI95=np.quantile(draws, [0.025, 0.975]).tolist(),
            groups=len(sums),
        )
    report = dict(
        schema="minimol_gb1_assessment_v1",
        metrics=result,
        comparisons=delta,
        counts=dr["counts"],
        single_parameters=loaded[0][2]["parameters"],
        ensemble_parameters=sum(r["parameters"] for _, _, r in loaded),
        lock_sha256=sha256_file(out / "lock.json"),
        prediction_sha256=sha256_file(out / "predictions_before_labels.parquet"),
        code_sha256=sha256_file(__file__),
        scope=dr["scope"],
        publication=False,
        training_labels_used_only_in_train=True,
        no_test_selection=True,
        source_ingestion_label_QC=True,
        not_official_cv=True,
        not_heldout_protein=True,
    )
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["prepare", "controls", "train"]:
        child = sub.add_parser(name)
        child.add_argument("input")
        child.add_argument("--out", required=True)
        if name == "train":
            child.add_argument("--seed", type=int, choices=SEEDS, required=True)
            child.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
            child.add_argument("--seconds", type=int, default=120)
    e = sub.add_parser("evaluate")
    e.add_argument("protocol")
    e.add_argument("--runs", nargs=3, required=True)
    e.add_argument("--baseline", required=True)
    e.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("run")
    args = p.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.input, args.out)
        elif args.command == "controls":
            result = controls(args.input, args.out)
        elif args.command == "train":
            result = train(
                args.input, args.out, seed=args.seed, device=args.device, seconds=args.seconds
            )
        elif args.command == "evaluate":
            result = evaluate(args.protocol, args.runs, args.baseline, args.out)
        else:
            _, _, r = runtime(args.run)
            result = dict(status="VERIFIED_NATIVE_GB1", parameters=r["parameters"])
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        p.exit(2, f"gb1: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
