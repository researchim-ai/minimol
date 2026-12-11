"""Bounded two-species Saluki stability pilot; development gate precedes any test access."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol import lab_runtime as portable
from minimol import mrna_runtime as regions
from minimol import parquet_sealed as sealed
from minimol import research_mrna_context as previous
from minimol import research_mrna_transfer as transfer
from minimol import rna_cohort
from minimol import rna_stability_runtime as native

ROOT = Path(__file__).resolve().parents[2]


def protocol(config):
    c = json.loads(Path(config).read_text())
    if (
        c["schema"] != "minimol_rna_stability_v1"
        or c["seeds"] != [11, 29, 47]
        or c["epochs"] != 30
        or c["batch"] != 512
        or c["fit_seconds"] != 120
        or c["contexts"] != native.CONTEXTS
    ):
        raise ValueError("frozen bounded stability protocol required")
    for name, digest in c["pins"].items():
        if portable.sha(ROOT / name) != digest:
            raise ValueError("stability protocol dependency changed")
    return c


def groups(records, genes):
    parent = transfer.components(records).tolist()

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, gene in enumerate(genes):
        key = gene.casefold()
        if not key:
            raise ValueError("explicit nonempty gene identifiers required")
        if key in seen:
            a, b = find(i), find(seen[key])
            parent[max(a, b)] = min(a, b)
        else:
            seen[key] = i
    return np.array([find(i) for i in range(len(records))], np.int64)


def prepare(config, out):
    c = protocol(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    records, tracks, rows, counts = [], [], [], []
    for task, source in enumerate(c["sources"]):
        f = pd.read_parquet(ROOT / source["path"], columns=["gene", "sequence", "cds", "splice"])
        a = rna_cohort.inputs(f, dict(id=source["id"], kind="sugimoto"))
        rejected = {}
        start_count = len(rows)
        for i in range(len(f)):
            reason = None
            if not a.input_valid.iloc[i]:
                reason = str(a.reason.iloc[i])
            elif len(f.sequence.iloc[i]) > 25000:
                reason = "full_transcript_over_25000nt"
            else:
                track = np.asarray(f.splice.iloc[i])
                if (
                    track.ndim != 1
                    or len(track) != len(f.sequence.iloc[i])
                    or not np.isin(track, [0, 1]).all()
                ):
                    reason = "invalid_binary_splice_track"
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            seq = f.sequence.iloc[i]
            begin = int(a.utr5_length.iloc[i])
            end = len(seq) - int(a.utr3_length.iloc[i])
            records.append(dict(utr5=seq[:begin], cds=seq[begin:end], utr3=seq[end:]))
            tracks.append(track)
            rows.append(dict(task=task, source_row=i, gene=f.gene.iloc[i]))
        counts.append(dict(raw=len(f), admitted=len(rows) - start_count, rejected=rejected))
    f = pd.DataFrame(rows)
    g = groups(records, f.gene.tolist())
    u = np.array(
        [int(hashlib.sha256(f"202612071:{x}".encode()).hexdigest()[:16], 16) / 2**64 for x in g]
    )
    f["group"] = g
    f["role"] = np.where(u < 0.7, "train", np.where(u < 0.85, "validation", "test"))
    partitions = {
        str(t): {
            r: dict(
                rows=int(sum((f.task == t) & (f.role == r))),
                groups=int(f.loc[(f.task == t) & (f.role == r), "group"].nunique()),
            )
            for r in ["train", "validation", "test"]
        }
        for t in [0, 1]
    }
    if any(
        v[r]["groups"] < 200 for v in partitions.values() for r in ["train", "validation", "test"]
    ):
        raise ValueError("insufficient predeclared groups; no target access")
    maps, mask, numeric = native.encode(records, tracks)
    np.savez_compressed(out / "features.npz", maps=maps, mask=mask, numeric=numeric)
    f.to_parquet(out / "partition.parquet", index=False)
    for task, source in enumerate(c["sources"]):
        bits, valid = sealed.float32_bits(ROOT / source["path"], "target")
        np.savez_compressed(out / f"sealed{task}.npz", bits=bits, valid=valid)
    result = dict(
        status="INPUT_SPLIT_AND_UINT32_TARGET_SEALS_READY",
        counts=counts,
        partitions=partitions,
        target_columns_decoded=[],
        grouping="joint nonempty region identities and casefold gene symbols; not full orthology/homology",
        protocol_sha256=portable.sha(config),
        files={p.name: portable.sha(p) for p in out.iterdir()},
    )
    previous.write(out / "report.json", result)
    return result


def data(path):
    root = Path(path)
    previous.checked_run(root)
    frame = pd.read_parquet(root / "partition.parquet")
    with np.load(root / "features.npz", allow_pickle=False) as z:
        return frame, z["maps"], z["mask"], z["numeric"]


def labels(root, frame, role):
    if role not in ["train", "validation"]:
        raise ValueError("development loader cannot decode test targets")
    out = np.empty(int(sum(frame.role == role)), float)
    selected = frame[frame.role == role]
    for task in [0, 1]:
        which = selected.task.to_numpy() == task
        with np.load(Path(root) / f"sealed{task}.npz", allow_pickle=False) as z:
            out[which] = sealed.select_float(
                z["bits"], z["valid"], selected.loc[which, "source_row"].to_numpy(int)
            )
    return out


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def fit(maps, mask, numeric, tasks, y, train_ids, val_ids, state, seed, out, seconds):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    net = native.Network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    tx = (numeric - np.asarray(state["mean"])[tasks]) / np.asarray(state["scale"])[tasks]
    target = (y - np.asarray(state["target_mean"])[tasks]) / np.asarray(state["target_scale"])[
        tasks
    ]
    active = sorted(set(tasks[train_ids]))
    weights = np.array(
        [
            len(train_ids) / (len(active) * sum(tasks[train_ids] == t)) if t in active else 0
            for t in [0, 1]
        ]
    )
    rng = np.random.default_rng(seed)
    best, checkpoint, history, best_epoch = float("inf"), None, [], None
    start = time.monotonic()
    for epoch in range(1, 31):
        order = rng.permutation(train_ids)
        net.train()
        complete = True
        for off in range(0, len(order), 512):
            if time.monotonic() - start >= seconds:
                complete = False
                break
            ids = order[off : off + 512]
            optimizer.zero_grad(set_to_none=True)
            pred = net(
                torch.from_numpy(maps[ids]),
                torch.from_numpy(mask[ids]),
                torch.from_numpy(tx[ids].astype(np.float32)),
                torch.from_numpy(tasks[ids]),
            )
            loss = (
                (pred - torch.from_numpy(target[ids].astype(np.float32))) ** 2
                * torch.from_numpy(weights[tasks[ids]].astype(np.float32))
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        if not complete:
            break
        pv = native.predict(
            net, maps[val_ids], mask[val_ids], numeric[val_ids], tasks[val_ids], state
        )
        score = float(
            np.mean(
                [
                    mae(y[val_ids][tasks[val_ids] == t], pv[tasks[val_ids] == t])
                    / state["target_scale"][t]
                    for t in active
                ]
            )
        )
        history.append(dict(epoch=epoch, macro_standardized_mae=score))
        if score < best:
            best, checkpoint, best_epoch = score, copy.deepcopy(net.state_dict()), epoch
    if checkpoint is None:
        raise ValueError("budget did not permit a completed epoch")
    net.load_state_dict(checkpoint)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(checkpoint, out / "weights.pt")
    previous.write(out / "history.json", history)
    pv = native.predict(net, maps[val_ids], mask[val_ids], numeric[val_ids], tasks[val_ids], state)
    np.savez_compressed(out / "validation.npz", rows=val_ids, prediction=pv)
    r = dict(
        seed=seed,
        active_contexts=[int(t) for t in active],
        parameters=sum(p.numel() for p in net.parameters()),
        best_epoch=best_epoch,
        complete_epochs=len(history),
        seconds=time.monotonic() - start,
        files={p.name: portable.sha(p) for p in out.iterdir()},
    )
    previous.write(out / "report.json", r)
    return pv, r


@threadpool_limits.wrap(limits=2)
def train(config, prepared, out):
    c = protocol(config)
    prepared = Path(prepared)
    pr = previous.checked_run(prepared)
    if pr["protocol_sha256"] != portable.sha(config):
        raise ValueError("prepared protocol binding differs")
    f, maps, mask, numeric = data(prepared)
    tasks = f.task.to_numpy(np.int64)
    tr = np.flatnonzero(f.role.to_numpy() == "train")
    va = np.flatnonzero(f.role.to_numpy() == "validation")
    y = np.full(len(f), np.nan)
    y[tr] = labels(prepared, f, "train")
    y[va] = labels(prepared, f, "validation")
    state = dict(
        mean=[],
        scale=[],
        target_mean=[],
        target_scale=[],
        fit_split="train_only",
        contexts=native.CONTEXTS,
    )
    for t in [0, 1]:
        ids = tr[tasks[tr] == t]
        state["mean"].append(numeric[ids].mean(0).tolist())
        state["scale"].append(np.maximum(numeric[ids].std(0), 1e-6).tolist())
        state["target_mean"].append(float(y[ids].mean()))
        state["target_scale"].append(float(max(y[ids].std(), 1e-6)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    previous.write(out / "normalization.json", state)
    x = regions.flat(maps, mask, numeric)
    values = {
        k: np.empty(len(va)) for k in ["constant", "linear", "extra_trees", "separate_ensemble"]
    }
    for t in [0, 1]:
        ids = tr[tasks[tr] == t]
        v = va[tasks[va] == t]
        mean = x[ids].mean(0)
        scale = np.maximum(x[ids].std(0), 1e-6)
        tx = (x[ids] - mean) / scale
        vx = (x[v] - mean) / scale
        ridge = Ridge(alpha=10.0, solver="lsqr", tol=1e-4, max_iter=200).fit(tx, y[ids])
        forest = ExtraTreesRegressor(
            n_estimators=64,
            max_depth=16,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=11,
            n_jobs=2,
        ).fit(tx, y[ids])
        arrays = dict(
            mean=mean,
            scale=scale,
            coefficient=ridge.coef_,
            intercept=np.asarray(ridge.intercept_),
            constant=np.asarray(np.median(y[ids])),
            **portable.forest_arrays(forest, False),
        )
        np.savez_compressed(out / f"controls{t}.npz", **arrays)
        for k in ["constant", "linear", "extra_trees"]:
            p = portable.numeric_predict(arrays, x[v], k, False)
            if k != "constant":
                reference = ridge.predict(vx) if k == "linear" else forest.predict(vx)
                if not np.allclose(p, reference, atol=1e-8, rtol=0):
                    raise ValueError("control export differs")
            values[k][tasks[va] == t] = p
    del x
    torch.set_num_threads(2)
    fits = []
    joint = []
    for family, active in [("joint", [0, 1]), ("human", [0]), ("mouse", [1])]:
        train_ids = tr[np.isin(tasks[tr], active)]
        val_ids = va[np.isin(tasks[va], active)]
        preds = []
        for seed in c["seeds"]:
            p, r = fit(
                maps,
                mask,
                numeric,
                tasks,
                y,
                train_ids,
                val_ids,
                state,
                seed,
                out / family / f"seed{seed}",
                c["fit_seconds"],
            )
            fits.append(dict(family=family, **r))
            preds.append(p)
        if family == "joint":
            joint = preds
        else:
            values["separate_ensemble"][np.isin(tasks[va], active)] = np.mean(preds, axis=0)
    values["ensemble"] = np.mean(joint, axis=0)
    for seed, p in zip(c["seeds"], joint, strict=True):
        values[f"seed{seed}"] = p
    scores = {
        str(t): {k: mae(y[va][tasks[va] == t], p[tasks[va] == t]) for k, p in values.items()}
        for t in [0, 1]
    }
    selected = [
        min(["constant", "linear", "extra_trees", "separate_ensemble"], key=scores[str(t)].get)
        for t in [0, 1]
    ]
    reference = float(
        np.mean([scores[str(t)][selected[t]] / state["target_scale"][t] for t in [0, 1]])
    )
    candidate = float(
        np.mean([scores[str(t)]["ensemble"] / state["target_scale"][t] for t in [0, 1]])
    )
    gain = 1 - candidate / reference
    gate = bool(
        gain >= 0.01
        and all(scores[str(t)]["ensemble"] <= 1.01 * scores[str(t)][selected[t]] for t in [0, 1])
    )
    np.savez_compressed(out / "validation_predictions.npz", rows=va, **values)
    report = dict(
        status="COMPLETE_NINE_FITS_DEVELOPMENT_GATE_PASSED"
        if gate
        else "COMPLETE_NINE_FITS_DEVELOPMENT_GATE_FAILED_TEST_CLOSED",
        protocol_sha256=portable.sha(config),
        prepared_report_sha256=portable.sha(prepared / "report.json"),
        fits=fits,
        validation_mae=scores,
        selected_controls=selected,
        macro_standardized_mae=dict(candidate=candidate, reference=reference, relative_gain=gain),
        development_gate_pass=gate,
        test_target_floats_decoded=False,
        new_fits=9,
        files={str(p.relative_to(out)): portable.sha(p) for p in out.rglob("*") if p.is_file()},
    )
    previous.write(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "train"])
    p.add_argument("--config", required=True)
    p.add_argument("--prepared")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.phase == "train" and not a.prepared:
        p.error("--prepared required")
    r = prepare(a.config, a.out) if a.phase == "prepare" else train(a.config, a.prepared, a.out)
    print(
        json.dumps(
            {k: v for k, v in r.items() if k not in ["files", "fits"]}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
