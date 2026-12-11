"""Frozen full-mRNA pilot: input split, uint32 label seal, controls, CNN and one holdout."""

import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol import lab_runtime as portable
from minimol import mrna_runtime as native
from minimol import parquet_sealed as sealed
from minimol import rna_cohort

ROOT = Path(__file__).resolve().parents[2]
ROLES = ["train", "validation", "test"]


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def protocol(path):
    c = json.loads(Path(path).read_text())
    if (
        c["schema"] != "minimol_mrna_context_protocol_v1"
        or c["seeds"] != [11, 29, 47]
        or c["bins"] != 16
        or c["epochs"] != 30
        or c["fit_seconds"] != 120
    ):
        raise ValueError("fixed three-seed bounded full-context protocol required")
    for p, d in c["pins"].items():
        if portable.sha(ROOT / p) != d:
            raise ValueError("frozen protocol dependency changed")
    return c


def split(frame, records):
    parent = list(range(len(frame)))
    seen = {}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (gene, record) in enumerate(zip(frame.gene, records, strict=True)):
        keys = [("gene", gene)] + [
            (r, hashlib.sha256(record[r].encode()).hexdigest()) for r in native.REGIONS if record[r]
        ]
        for key in keys:
            if key in seen:
                a, b = find(i), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    # Components use source row IDs so the preflight probe and formal split agree.
    groups = np.array([int(frame.iloc[find(i)].source_row) for i in range(len(frame))], np.int64)
    preview = {"DPM1", "SCYL3", "CFH", "FUCA2"}
    forced = set(groups[frame.gene.isin(preview)])
    roles = []
    for group in groups:
        value = int(hashlib.sha256(f"20261207:{group}".encode()).hexdigest()[:16], 16) / 2**64
        roles.append(
            "train" if group in forced or value < 0.7 else "validation" if value < 0.85 else "test"
        )
    return groups, np.array(roles)


def prepare(config, out):
    c = protocol(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    f = pd.read_parquet(ROOT / c["source"], columns=["gene", "sequence", "cds"])
    audited = rna_cohort.inputs(
        f.rename(columns={"gene": "gene"}), dict(id="rna.sugimoto2022", kind="sugimoto")
    )
    ids = audited.index[audited.input_valid].to_numpy()
    records = []
    for i in ids:
        row = audited.iloc[i]
        sequence = f.sequence.iloc[i]
        start = int(row.utr5_length)
        end = len(sequence) - int(row.utr3_length)
        records.append(dict(utr5=sequence[:start], cds=sequence[start:end], utr3=sequence[end:]))
    frame = pd.DataFrame(records)
    frame["gene"] = f.gene.iloc[ids].to_numpy()
    frame["source_row"] = ids
    groups, roles = split(frame, records)
    frame["group"] = groups
    frame["role"] = roles
    counts = {
        role: dict(rows=int(sum(roles == role)), groups=int(len(set(groups[roles == role]))))
        for role in ROLES
    }
    if (
        counts["test"]["groups"] < 200
        or min(counts[r]["groups"] for r in ["train", "validation"]) < 200
    ):
        raise ValueError("insufficient predeclared groups; no target access permitted")
    frame.to_parquet(out / "inputs.parquet", index=False)
    write(
        out / "partition.json",
        dict(
            source_rows=ids.tolist(),
            groups=groups.tolist(),
            roles=roles.tolist(),
            counts=counts,
            preview_genes_train=["DPM1", "SCYL3", "CFH", "FUCA2"],
            source_sha256=c["pins"][c["source"]],
            floating_targets_decoded=False,
        ),
    )
    maps, mask, numeric = native.encode(records)
    np.savez_compressed(out / "features.npz", maps=maps, mask=mask, numeric=numeric)
    bits, valid = sealed.float32_bits(ROOT / c["source"], "target")
    np.savez_compressed(out / "sealed_targets.npz", bits=bits, valid=valid)
    result = dict(
        schema="minimol_mrna_context_data_v1",
        status="INPUT_PARTITION_AND_UINT32_SEAL_READY",
        source=c["source"],
        counts=counts,
        rows=len(frame),
        source_rows=len(f),
        not_admitted_rows=len(f) - len(frame),
        target_representation="uint32 symbols; select rows before float view",
        test_floating_targets_decoded=False,
        protocol_sha256=portable.sha(config),
        files={p.name: portable.sha(p) for p in out.iterdir() if p.is_file()},
    )
    write(out / "report.json", result)
    return result


def data(root):
    root = Path(root)
    r = json.loads((root / "report.json").read_text())
    for name, d in r["files"].items():
        if portable.sha(root / name) != d:
            raise ValueError("prepared data changed")
    frame = pd.read_parquet(root / "inputs.parquet")
    with np.load(root / "features.npz", allow_pickle=False) as z:
        maps, mask, numeric = (z[k].copy() for k in ["maps", "mask", "numeric"])
    return r, frame, maps, mask, numeric


def labels(root, frame, role):
    if role not in ["train", "validation"]:
        raise ValueError("training label loader cannot open heldout targets")
    rows = frame.loc[frame.role == role, "source_row"].to_numpy(int)
    with np.load(Path(root) / "sealed_targets.npz", allow_pickle=False) as z:
        return sealed.select_float(z["bits"], z["valid"], rows)


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


@threadpool_limits.wrap(limits=2)
def controls(config, out):
    c = protocol(config)
    r, f, maps, mask, numeric = data(ROOT / c["data"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    train = f.role.to_numpy() == "train"
    val = f.role.to_numpy() == "validation"
    y, vy = labels(ROOT / c["data"], f, "train"), labels(ROOT / c["data"], f, "validation")
    x = native.flat(maps, mask, numeric)
    mean = x[train].mean(0)
    scale = x[train].std(0)
    scale[scale < 1e-6] = 1.0
    tx = (x[train] - mean) / scale
    vx = (x[val] - mean) / scale
    start = time.monotonic()
    ridge = Ridge(alpha=10.0, solver="lsqr", tol=1e-4, max_iter=200).fit(tx, y)
    forest = ExtraTreesRegressor(
        n_estimators=64,
        max_depth=16,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=2,
        random_state=11,
    ).fit(tx, y)
    arrays = {
        "mean": mean,
        "scale": scale,
        "coefficient": ridge.coef_,
        "intercept": np.array(ridge.intercept_),
        "constant": np.array(np.median(y)),
        **portable.forest_arrays(forest, False),
    }
    np.savez_compressed(out / "controls.npz", **arrays)
    values = {
        k: portable.numeric_predict(arrays, x[val], k, False)
        for k in ["constant", "linear", "extra_trees"]
    }
    errors = dict(
        linear=float(np.max(np.abs(values["linear"] - ridge.predict(vx)))),
        extra_trees=float(np.max(np.abs(values["extra_trees"] - forest.predict(vx)))),
    )
    if max(errors.values()) > 1e-8:
        raise ValueError("control export parity failed")
    scores = {k: mae(vy, p) for k, p in values.items()}
    selected = min(scores, key=scores.get)
    np.savez_compressed(out / "validation_predictions.npz", **values)
    state = dict(
        numeric_mean=numeric[train].mean(0).tolist(),
        numeric_scale=np.maximum(numeric[train].std(0), 1e-6).tolist(),
        target_mean=float(y.mean()),
        target_scale=float(max(y.std(), 1e-6)),
        fit_split="train",
    )
    write(out / "normalization.json", state)
    result = dict(
        status="COMPLETE_FIXED_CONTROLS",
        selected=selected,
        validation_mae=scores,
        export_parity=errors,
        seconds=time.monotonic() - start,
        data_report_sha256=portable.sha(ROOT / c["data"] / "report.json"),
        protocol_sha256=portable.sha(config),
        test_targets_decoded=False,
        files={p.name: portable.sha(p) for p in out.iterdir() if p.is_file()},
    )
    write(out / "report.json", result)
    return result


@threadpool_limits.wrap(limits=2)
def train(config, seed, out):
    c = protocol(config)
    if seed not in c["seeds"]:
        raise ValueError("fixed seed required")
    r, f, maps, mask, numeric = data(ROOT / c["data"])
    y = labels(ROOT / c["data"], f, "train")
    vy = labels(ROOT / c["data"], f, "validation")
    state = json.loads((ROOT / c["controls"] / "normalization.json").read_text())
    train_ids = np.flatnonzero(f.role.to_numpy() == "train")
    val_ids = np.flatnonzero(f.role.to_numpy() == "validation")
    normalized = (numeric - np.array(state["numeric_mean"], np.float32)) / np.array(
        state["numeric_scale"], np.float32
    )
    target = (y - state["target_mean"]) / state["target_scale"]
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    net = native.Network()
    parameters = sum(p.numel() for p in net.parameters())
    if parameters > 250000:
        raise ValueError("parameter budget exceeded")
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    generator = np.random.default_rng(seed)
    history = []
    best = float("inf")
    best_state = None
    best_epoch = None
    steps = 0
    partial_steps = 0
    start = time.monotonic()
    for epoch in range(1, c["epochs"] + 1):
        order = generator.permutation(len(train_ids))
        net.train()
        complete = True
        for offset in range(0, len(order), c["batch"]):
            if time.monotonic() - start >= c["fit_seconds"]:
                complete = False
                break
            indexes = order[offset : offset + c["batch"]]
            ids = train_ids[indexes]
            optimizer.zero_grad(set_to_none=True)
            p = net(
                torch.from_numpy(maps[ids]),
                torch.from_numpy(mask[ids]),
                torch.from_numpy(normalized[ids]),
            )
            loss = torch.nn.functional.mse_loss(
                p, torch.from_numpy(target[indexes].astype(np.float32))
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            steps += 1
            partial_steps += 1
        if not complete:
            break
        predictions = native.neural_predict(
            net, maps[val_ids], mask[val_ids], numeric[val_ids], state
        )
        score = mae(vy, predictions)
        history.append(dict(epoch=epoch, validation_mae=score, steps=steps))
        partial_steps = 0
        if score < best:
            best = score
            best_state = copy.deepcopy(net.state_dict())
            best_epoch = epoch
        if time.monotonic() - start >= c["fit_seconds"]:
            break
    if best_state is None:
        raise ValueError("budget did not permit a complete training epoch")
    net.load_state_dict(best_state)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, out / "weights.pt")
    write(out / "history.json", history)
    prediction = native.neural_predict(net, maps[val_ids], mask[val_ids], numeric[val_ids], state)
    np.savez_compressed(out / "validation_predictions.npz", prediction=prediction)
    shutil.copyfile(ROOT / c["controls"] / "normalization.json", out / "normalization.json")
    result = dict(
        status="COMPLETE_BOUNDED_FIT",
        seed=seed,
        parameters=parameters,
        best_epoch=best_epoch,
        complete_epochs=len(history),
        optimizer_steps=steps,
        discarded_partial_epoch_steps=partial_steps,
        validation_mae=mae(vy, prediction),
        seconds=time.monotonic() - start,
        device="cpu",
        cpu_threads=2,
        stopping="MAX_EPOCHS" if len(history) == 30 else "TIME_BUDGET_COMPLETE_CHECKPOINTS_ONLY",
        test_targets_decoded=False,
        protocol_sha256=portable.sha(config),
        files={p.name: portable.sha(p) for p in out.iterdir() if p.is_file()},
    )
    write(out / "report.json", result)
    return result


def checked_run(path):
    root = Path(path)
    r = json.loads((root / "report.json").read_text())
    for name, d in r["files"].items():
        if portable.sha(root / name) != d:
            raise ValueError("run file changed")
    return r


def predict_test(config, out):
    c = protocol(config)
    r, f, maps, mask, numeric = data(ROOT / c["data"])
    controls_root = ROOT / c["controls"]
    cr = checked_run(controls_root)
    runs = {seed: ROOT / c["runs"][str(seed)] for seed in c["seeds"]}
    pins = {str(controls_root / "report.json"): portable.sha(controls_root / "report.json")}
    for seed, root in runs.items():
        run = checked_run(root)
        if run["status"] != "COMPLETE_BOUNDED_FIT" or run["seed"] != seed:
            raise ValueError("all three completed seeds required")
        pins[str(root / "report.json")] = portable.sha(root / "report.json")
    ids = np.flatnonzero(f.role.to_numpy() == "test")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    state = json.loads((controls_root / "normalization.json").read_text())
    with np.load(controls_root / "controls.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    x = native.flat(maps[ids], mask[ids], numeric[ids])
    values = {
        k: portable.numeric_predict(arrays, x, k, False)
        for k in ["constant", "linear", "extra_trees"]
    }
    for seed, root in runs.items():
        net = native.Network()
        net.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
        values[f"seed{seed}"] = native.neural_predict(
            net, maps[ids], mask[ids], numeric[ids], state
        )
    values["ensemble"] = np.mean([values[f"seed{s}"] for s in c["seeds"]], axis=0)
    np.savez_compressed(
        out / "predictions.npz",
        source_row=f.source_row.to_numpy(int)[ids],
        group=f.group.to_numpy(int)[ids],
        **values,
    )
    result = dict(
        status="ALL_HELDOUT_PREDICTIONS_SAVED_BEFORE_FLOAT_TARGETS",
        protocol_sha256=portable.sha(config),
        training_report_pins=pins,
        selected_control=cr["selected"],
        rows=len(ids),
        groups=len(set(f.group.to_numpy()[ids])),
        test_floating_targets_decoded=False,
        prediction_sha256=portable.sha(out / "predictions.npz"),
    )
    write(out / "report.json", result)
    return result


def score(y, values, groups, control):
    scores = {
        name: dict(mae=mae(y, p), rmse=float(np.sqrt(np.mean((y - p) ** 2))))
        for name, p in values.items()
    }
    delta = np.abs(values["ensemble"] - y) - np.abs(values[control] - y)
    _, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    rng = np.random.default_rng(20261207)
    draws = []
    for _ in range(2000):
        draw = rng.integers(0, len(sums), len(sums))
        draws.append(float(sums[draw].sum() / counts[draw].sum()))
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    relative = 1 - scores["ensemble"]["mae"] / scores[control]["mae"]
    return dict(
        metrics=scores,
        selected_control=control,
        ensemble_minus_control_mae=float(delta.mean()),
        paired_group_ci95=ci,
        bootstrap_draws=2000,
        relative_mae_gain=relative,
        quality_gate_pass=bool(ci[1] < 0 and relative >= 0.01),
    )


def assess(config, predictions, out):
    c = protocol(config)
    p = Path(predictions)
    r = json.loads((p / "report.json").read_text())
    if (
        r["status"] != "ALL_HELDOUT_PREDICTIONS_SAVED_BEFORE_FLOAT_TARGETS"
        or portable.sha(p / "predictions.npz") != r["prediction_sha256"]
    ):
        raise ValueError("frozen full predictions required before target access")
    for path, d in r["training_report_pins"].items():
        if portable.sha(path) != d:
            raise ValueError("frozen training report changed")
    with np.load(p / "predictions.npz", allow_pickle=False) as z:
        rows = z["source_row"].copy()
        groups = z["group"].copy()
        values = {k: z[k].copy() for k in z.files if k not in {"source_row", "group"}}
    if len(set(groups)) < 200:
        raise ValueError("heldout group gate failed")
    with np.load(ROOT / c["data"] / "sealed_targets.npz", allow_pickle=False) as z:
        y = sealed.select_float(z["bits"], z["valid"], rows)
        # Only NOW use Arrow's FLOAT decoder, independently verifying the bit reader.
        original = pd.read_parquet(ROOT / c["source"], columns=["target"]).target.to_numpy()
        original_valid = ~pd.isna(original)
        if not np.array_equal(original_valid, z["valid"]) or not np.array_equal(
            original[original_valid].astype(np.float32).view(np.uint32), z["bits"][original_valid]
        ):
            raise ValueError("independent source Float32 decoder verification failed")
    result = score(y, values, groups, r["selected_control"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "labels.npz", source_row=rows, target=y)
    result.update(
        status="COMPLETE_ONE_HELDOUT_DEVELOPMENT_SOURCE_ASSESSMENT",
        prediction_report_sha256=portable.sha(p / "report.json"),
        predictions_sha256=r["prediction_sha256"],
        labels_sha256=portable.sha(out / "labels.npz"),
        original_float_decoder_verified=True,
        scope="new Sugimoto task,gene/identity heldout within study; not external confirmation of old eGFP model,not strictlyblind public-preview source",
        no_test_retuning=True,
    )
    write(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    for name in ["prepare", "controls", "train", "predict", "assess"]:
        q = sub.add_parser(name)
        q.add_argument("config")
        q.add_argument("--out", required=True)
        if name == "train":
            q.add_argument("--seed", type=int, required=True)
        if name == "assess":
            q.add_argument("--predictions", required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(2)
    if a.operation == "prepare":
        result = prepare(a.config, a.out)
    elif a.operation == "controls":
        result = controls(a.config, a.out)
    elif a.operation == "train":
        result = train(a.config, a.seed, a.out)
    elif a.operation == "predict":
        result = predict_test(a.config, a.out)
    else:
        result = assess(a.config, a.predictions, a.out)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
