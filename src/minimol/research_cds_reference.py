"""Bounded real-reference CDS pilot:compact CNN and a matched local7mer control."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from minimol import research_cds_data as data
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.models.cds_cnn import MinimolCDS
from minimol.research_gb1 import setup
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]


def network():
    return MinimolCDS("5m", channels=32, n_blocks=6, dropout=0.05)


def dependencies():
    parent = Path(__file__).parent
    return {
        name: sha256_file(parent / name)
        for name in [
            "research_cds_data.py",
            "research_gb1.py",
            "models/cds_cnn.py",
            "models/blocks.py",
            "models/presets.py",
        ]
    }


def protocol(path):
    p = read_json(path)
    expected = dict(
        schema="minimol_cds_reference_protocol_v1",
        seeds=SEEDS,
        epochs=30,
        batch=64,
        lr=0.001,
        weight_decay=0.001,
        patience=7,
        min_epochs=8,
        selection="validation_macro_MCC",
        threshold=0.5,
        kmer_k=7,
        prior_strength=20.0,
    )
    if set(p) != set(expected) | {"data", "data_report_sha256"} or any(
        p.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("fixed real-CDS protocol required")
    root, r = data.load(p["data"])
    if sha256_file(root / "report.json") != p["data_report_sha256"] or r["edge"] < (
        network().receptive_field_bp // 2
    ):
        raise ValueError("dataset identity or receptive-field edge guard mismatch")
    return p, root, r


def encode(codes, device="cpu"):
    return (
        torch.nn.functional.one_hot(torch.as_tensor(codes, dtype=torch.long, device=device), 5)
        .permute(0, 2, 1)
        .float()
    )


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def probability(model, codes, device="cpu"):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(codes), 64):
            x = encode(codes[start : start + 64], device)
            result.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(result)


def metrics(labels, probabilities, mask, *, ap=False):
    result = {}
    for i, name in enumerate(["plus", "minus"]):
        y = labels[:, i, :][mask].astype(bool)
        probabilities_i = probabilities[:, i, :][mask].astype(float)
        p = probabilities_i >= 0.5
        tp = int((y & p).sum())
        fp = int((~y & p).sum())
        fn = int((y & ~p).sum())
        tn = int((~y & ~p).sum())
        denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        row = dict(
            f1=2 * tp / max(2 * tp + fp + fn, 1),
            mcc=(tp * tn - fp * fn) / denom if denom else 0.0,
            brier=float(np.mean((probabilities_i - y) ** 2)),
            positive_fraction=float(y.mean()),
        )
        if ap:
            row["auprc"] = float(average_precision_score(y, probabilities_i)) if y.any() else None
        result[name] = row
    result["macro_mcc"] = float(np.mean([result[s]["mcc"] for s in ["plus", "minus"]]))
    result["macro_f1"] = float(np.mean([result[s]["f1"] for s in ["plus", "minus"]]))
    return result


def kmer(codes):
    values = np.zeros((len(codes), codes.shape[1] - 6), np.int64)
    valid = np.ones_like(values, dtype=bool)
    for j in range(7):
        c = codes[:, j : j + values.shape[1]]
        valid &= c < 4
        values = values * 4 + np.where(c < 4, c, 0)
    return values, valid


def baseline(protocol_path, out):
    p, root, r = protocol(protocol_path)
    t = arrays(root / "train.npz")
    v = arrays(root / "validation.npz")
    ids, valid = kmer(t["codes"])
    mask = t["mask"][:, 3:-3] & valid
    counts = np.bincount(ids[mask], minlength=4**7)
    prior = np.array([t["labels"][:, i, :][t["mask"]].mean() for i in [0, 1]])
    table = []
    for i in [0, 1]:
        positive = np.bincount(ids[mask], weights=t["labels"][:, i, 3:-3][mask], minlength=4**7)
        table.append((positive + p["prior_strength"] * prior[i]) / (counts + p["prior_strength"]))
    table = np.array(table)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    np.savez_compressed(out / "model.npz", table=table, prior=prior)
    predictions = baseline_probabilities(table, prior, v["codes"])
    report = dict(
        schema="minimol_cds_7mer_control_v1",
        parameters=int(table.size + prior.size),
        validation=metrics(v["labels"], predictions, v["mask"]),
        protocol_sha256=sha256_file(protocol_path),
        model_sha256=sha256_file(out / "model.npz"),
        code_sha256=sha256_file(__file__),
        test_labels_read=False,
    )
    write_json(out / "report.json", report)
    return report


def baseline_probabilities(table, prior, codes):
    ids, valid = kmer(codes)
    values = np.broadcast_to(prior[None, :, None], (len(codes), 2, codes.shape[1])).copy()
    for i in [0, 1]:
        values[:, i, 3:-3] = np.where(valid, table[i, ids], prior[i])
    return values


def train(protocol_path, out, *, seed=11, device="cpu", seconds=120):
    if seed not in SEEDS or not 1 <= seconds <= 120:
        raise ValueError("fixed seed and bounded budget required")
    setup(device)
    p, root, dr = protocol(protocol_path)
    t = arrays(root / "train.npz")
    v = arrays(root / "validation.npz")
    torch.manual_seed(seed)
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best, best_key, best_epoch, history = None, None, 0, []
    started = time.monotonic()
    partial = 0
    for epoch in range(1, p["epochs"] + 1):
        model.train()
        losses = []
        complete = True
        for batch in torch.randperm(len(t["codes"]), generator=generator).split(p["batch"]):
            if time.monotonic() - started >= seconds:
                complete = False
                partial = len(losses)
                break
            ix = batch.numpy()
            x = encode(t["codes"][ix], device)
            y = torch.as_tensor(t["labels"][ix], dtype=torch.float32, device=device)
            mask = torch.as_tensor(t["mask"][ix], dtype=torch.float32, device=device)[:, None, :]
            optimizer.zero_grad(set_to_none=True)
            loss = (
                nn.functional.binary_cross_entropy_with_logits(model(x), y, reduction="none") * mask
            ).sum() / (2 * mask.sum())
            if not torch.isfinite(loss):
                raise ValueError("nonfinite CDS loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        if not complete:
            break
        result = metrics(v["labels"], probability(model, v["codes"], device), v["mask"])
        key = (-result["macro_mcc"], -result["macro_f1"])
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=result))
        if best_key is None or key < best_key:
            best_key, best_epoch = key, epoch
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        if epoch >= p["min_epochs"] and epoch - best_epoch >= p["patience"]:
            break
    if best is None:
        raise ValueError("no complete epoch;no candidate saved")
    model.load_state_dict(best)
    vp = probability(model, v["codes"], device)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(best, out / "model.pt")
    np.savez_compressed(out / "validation_predictions.npz", probabilities=vp)
    report = dict(
        schema="minimol_cds_reference_model_v1",
        seed=seed,
        parameters=sum(w.numel() for w in model.parameters()),
        receptive_field_bp=model.receptive_field_bp,
        edge=dr["edge"],
        width=dr["width"],
        history=history,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        partial_steps_discarded=partial,
        fit_seconds=time.monotonic() - started,
        validation=metrics(v["labels"], vp, v["mask"]),
        model_sha256=sha256_file(out / "model.pt"),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        protocol_sha256=sha256_file(protocol_path),
        data_report_sha256=sha256_file(root / "report.json"),
        teacher_used=False,
        rights="LOCAL_USE",
        publication=False,
        scope=dr["scope"],
    )
    write_json(out / "report.json", report)
    return report


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_cds_reference_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
        or sha256_file(root / "model.pt") != r["model_sha256"]
    ):
        raise ValueError("real-CDS model/runtime changed")
    model = network()
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def predict(run, records):
    setup("cpu")
    model, r = runtime(run)
    if not records or any(
        not isinstance(x.get("sequence"), str)
        or len(x["sequence"]) != r["width"]
        or set(x["sequence"]) - set("ACGTN")
        for x in records
    ):
        raise ValueError("full directional1024bp ACGTN windows required")
    codes = np.array([["ACGTN".index(c) for c in x["sequence"]] for x in records], np.uint8)
    values = probability(model, codes)
    return [
        dict(
            p_cds_plus=p[0].tolist(),
            p_cds_minus=p[1].tolist(),
            valid_center=[r["edge"], r["width"] - r["edge"]],
            valid_mask=[
                r["edge"] <= j < r["width"] - r["edge"] and c != "N"
                for j, c in enumerate(record["sequence"])
            ],
            scope="reference-annotation estimate;not a complete gene annotation",
        )
        for p, record in zip(values, records, strict=True)
    ]


def evaluate(protocol_path, runs, control, out):
    p, root, dr = protocol(protocol_path)
    loaded = [runtime(run) for run in runs]
    if (
        len(loaded) != 3
        or [r["seed"] for _, r in loaded] != SEEDS
        or any(r["protocol_sha256"] != sha256_file(protocol_path) for _, r in loaded)
    ):
        raise ValueError("all fixed matched seeds required")
    control = workspace_path(control, "artifacts")
    cr = read_json(control / "report.json")
    if (
        cr["code_sha256"] != sha256_file(__file__)
        or cr["protocol_sha256"] != sha256_file(protocol_path)
        or sha256_file(control / "model.npz") != cr["model_sha256"]
    ):
        raise ValueError("control identity changed")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(
        out / "lock.json",
        dict(
            protocol_sha256=sha256_file(protocol_path),
            data_report_sha256=sha256_file(root / "report.json"),
            models={str(run): sha256_file(Path(run) / "report.json") for run in runs},
            control=sha256_file(control / "report.json"),
            code_sha256=sha256_file(__file__),
            weights=[1 / 3] * 3,
        ),
    )
    inputs = np.load(root / "test_inputs.npz", allow_pickle=False)
    pred = {f"seed{r['seed']}": probability(model, inputs["codes"]) for model, r in loaded}
    pred["ensemble"] = np.mean(list(pred.values()), axis=0)
    b = np.load(control / "model.npz", allow_pickle=False)
    pred["7mer"] = baseline_probabilities(b["table"], b["prior"], inputs["codes"])
    pred["constant"] = np.broadcast_to(b["prior"][None, :, None], pred["ensemble"].shape)
    np.savez_compressed(out / "predictions_before_labels.npz", **pred)
    # First assessment label decode follows all frozen candidate and control predictions.
    targets = np.load(root / "test_labels.npz", allow_pickle=False)["labels"]
    report = dict(
        schema="minimol_cds_reference_assessment_v1",
        metrics={
            name: metrics(targets, values, inputs["mask"], ap=True) for name, values in pred.items()
        },
        counts=dr["counts"],
        source_species=dr["sources"],
        single_parameters=loaded[0][1]["parameters"],
        ensemble_parameters=sum(r["parameters"] for _, r in loaded),
        code_sha256=sha256_file(__file__),
        scope=dr["scope"],
        labels="reference annotations,not independent wet-lab truth",
        threshold=0.5,
        teacher_used=False,
        publication=False,
        no_test_selection=True,
    )
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["baseline", "train"]:
        child = sub.add_parser(name)
        child.add_argument("protocol")
        child.add_argument("--out", required=True)
        if name == "train":
            child.add_argument("--seed", type=int, choices=SEEDS, required=True)
            child.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
            child.add_argument("--seconds", type=int, default=120)
    e = sub.add_parser("evaluate")
    e.add_argument("protocol")
    e.add_argument("--runs", nargs=3, required=True)
    e.add_argument("--control", required=True)
    e.add_argument("--out", required=True)
    args = p.parse_args(argv)
    result = (
        baseline(args.protocol, args.out)
        if args.command == "baseline"
        else train(
            args.protocol, args.out, seed=args.seed, device=args.device, seconds=args.seconds
        )
        if args.command == "train"
        else evaluate(args.protocol, args.runs, args.control, args.out)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
