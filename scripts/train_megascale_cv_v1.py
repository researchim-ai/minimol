"""Finite TRAIN-only Ridge/residual selection, then one fixed development check."""

import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from train_megascale_v1 import inputs

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.lab_runtime import numeric_predict
from minimol.megascale_cv import combine, folds, residual_network, select
from minimol.megascale_training import components, summarize, weights

CONFIG = Path("configs/research/megascale_cv_v1.json")


def ridge_fit(x, y, w, alpha, path):
    with threadpool_limits(limits=2):
        model = Ridge(alpha=alpha).fit(x, y, sample_weight=w)
    arrays = dict(
        coefficient=model.coef_,
        intercept=np.asarray(model.intercept_),
        mean=np.zeros(601),
        scale=np.ones(601),
    )
    np.savez_compressed(path, **arrays)
    return arrays


def linear(arrays, x):
    return numeric_predict(arrays, x, "linear", False)


def neural_fit(train, eval_data, base, weight, c, directory, tick):
    residual = train["y"] - base
    center = float(np.average(residual, weights=weight))
    scale = float(np.sqrt(np.average((residual - center) ** 2, weights=weight)))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("finite nonconstant TRAIN residual required")
    x = torch.from_numpy(train["site"]).cuda()
    mask = torch.from_numpy(train["mask"]).cuda()
    y = torch.from_numpy((residual / scale).astype(np.float32)).cuda()
    w = torch.from_numpy(weight).cuda()
    vx = torch.from_numpy(eval_data["site"]).cuda()
    vm = torch.from_numpy(eval_data["mask"]).cuda()
    predictions = {}
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        net = residual_network().cuda()
        optimizer = torch.optim.AdamW(net.parameters(), lr=c["learning_rate"], weight_decay=0.01)
        for step in range(c["updates"]):
            if time.monotonic() - tick > c["wall_seconds"]:
                raise TimeoutError("fixed CV suite budget exceeded")
            ids = torch.randint(len(y), (c["batch"],), device="cuda")
            net.train()
            optimizer.zero_grad(set_to_none=True)
            loss = (((net(x[ids], mask[ids]) - y[ids]) ** 2) * w[ids]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            optimizer.step()
        net.eval()
        parts = []
        with torch.inference_mode():
            for start in range(0, len(vx), 4096):
                parts.append(net(vx[start : start + 4096], vm[start : start + 4096]).cpu().numpy())
        predictions[f"seed{seed}"] = (
            np.concatenate(parts) * scale if parts else np.empty(0, np.float32)
        )
        torch.save(
            {k: v.cpu() for k, v in net.state_dict().items()}, directory / f"residual_seed{seed}.pt"
        )
    predictions["mean"] = np.mean(list(predictions.values()), axis=0)
    np.savez_compressed(directory / "residual_predictions.npz", **predictions)
    return predictions["mean"], scale


def subset(data, selected):
    return {key: value[selected] for key, value in data.items()}


def run():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"fixed CV source/input changed:{path}")
    if (
        c["folds"] != 5
        or c["alphas"] != [1, 10, 100]
        or c["strengths"] != [0.1, 0.25, 0.5]
        or c["seeds"] != [11, 29, 47]
    ):
        raise ValueError("fixed bounded CV grid required")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise ValueError("GPU0 with2GiB available required")
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "started.json", dict(status="RUNNING", protocol_sha256=sha(CONFIG)))
    lock = json.loads(Path(c["split_lock"]).read_text())
    mapping = components(lock)
    refs = pq.read_table(c["train"], columns=["reference_id"]).column("reference_id").to_pylist()
    assignment = folds(lock, set(refs), c["folds"])
    write(root / "fold_lock.json", dict(assignments=assignment, protocol_sha256=sha(CONFIG)))
    torch.set_num_threads(2)
    prep = time.monotonic()
    train = inputs(c["train"], "train", lock)
    prep_seconds = time.monotonic() - prep
    fold_index = np.array([assignment[key] for key in train["reference"]])
    names = ["ridge1", "ridge10", "ridge100", "residual0.1", "residual0.25", "residual0.5"]
    oof = {name: np.full(len(refs), np.nan) for name in names}
    reports = []
    tick = time.monotonic()
    for heldout in range(c["folds"]):
        directory = root / f"fold{heldout}"
        directory.mkdir()
        valid = fold_index == heldout
        ftrain = subset(train, ~valid)
        fval = subset(train, valid)
        w = weights(ftrain["reference"], mapping)
        base = None
        for alpha in c["alphas"]:
            arrays = ridge_fit(ftrain["x"], ftrain["y"], w, alpha, directory / f"ridge{alpha}.npz")
            oof[f"ridge{alpha}"][valid] = linear(arrays, fval["x"])
            if alpha == 10:
                base = linear(arrays, ftrain["x"])
        correction, scale = neural_fit(ftrain, fval, base, w, c, directory, tick)
        for strength in c["strengths"]:
            oof[f"residual{strength}"][valid] = combine(oof["ridge10"][valid], correction, strength)
        scores = {
            name: summarize(fval["y"], p[valid], fval["reference"], mapping)
            for name, p in oof.items()
        }
        reports.append(scores)
        write(
            directory / "report.json",
            dict(
                reports=scores,
                scale=scale,
                train_references=sorted(set(ftrain["reference"])),
                heldout_references=sorted(set(fval["reference"])),
                train_rows=len(ftrain["y"]),
                heldout_rows=len(fval["y"]),
            ),
        )
        print(
            json.dumps(
                dict(
                    stage="CV_FOLD_COMPLETED",
                    fold=heldout,
                    ridge_mae=scores["ridge10"]["component_macro_mae"],
                    best_mae=min(s["component_macro_mae"] for s in scores.values()),
                )
            ),
            flush=True,
        )
    if not all(np.isfinite(p).all() for p in oof.values()):
        raise ValueError("all TRAIN rows require one OOF prediction")
    aggregate = {
        name: summarize(train["y"], p, train["reference"], mapping) for name, p in oof.items()
    }
    chosen = select(aggregate, reports)
    np.savez_compressed(root / "oof_predictions.npz", **oof)
    write(
        root / "selection.json",
        dict(
            method=chosen,
            reports=aggregate,
            protocol_sha256=sha(CONFIG),
            validation_targets_loaded=False,
            note="Development CV selects one recipe; correlated overlapping TRAIN folds, not independent confirmation",
        ),
    )
    print(json.dumps(dict(stage="TRAIN_SELECTION_FROZEN", method=chosen)), flush=True)
    # Freeze all-fit model payloads BEFORE the first load of validation targets.
    final = root / "final"
    final.mkdir()
    w = weights(train["reference"], mapping)
    baseline_path = Path(c["controls"]) / "ridge.npz"
    if chosen in ["ridge10"] or chosen.startswith("residual"):
        with np.load(baseline_path, allow_pickle=False) as arrays:
            arrays = {key: arrays[key].copy() for key in arrays.files}
        np.savez_compressed(final / "ridge.npz", **arrays)
    else:
        arrays = ridge_fit(train["x"], train["y"], w, int(chosen[5:]), final / "ridge.npz")
    scale = None
    if chosen.startswith("residual"):
        # Empty evaluation view: persist finalweights without inspecting validation.
        empty = {key: value[:0] for key, value in train.items()}
        _, scale = neural_fit(train, empty, linear(arrays, train["x"]), w, c, final, tick)
    write(
        final / "model_lock.json",
        dict(
            method=chosen,
            scale=scale,
            selection_sha256=sha(root / "selection.json"),
            files={p.name: sha(p) for p in final.iterdir() if p.is_file()},
        ),
    )
    validation = inputs(c["validation"], "validation", lock)
    base = linear(arrays, validation["x"])
    prediction = base
    if chosen.startswith("residual"):
        predictions = []
        vx = torch.from_numpy(validation["site"]).cuda()
        vm = torch.from_numpy(validation["mask"]).cuda()
        for seed in c["seeds"]:
            model = residual_network().cuda().eval()
            model.load_state_dict(
                torch.load(
                    final / f"residual_seed{seed}.pt", map_location="cuda", weights_only=True
                )
            )
            with torch.inference_mode():
                predictions.append(model(vx, vm).cpu().numpy() * scale)
        correction = np.mean(predictions, axis=0)
        prediction = combine(base, correction, float(chosen[len("residual") :]))
    with np.load(Path(c["controls"]) / "validation_predictions.npz", allow_pickle=False) as cache:
        cached = {name: cache[name].copy() for name in ["ridge", "extra_trees"]}
    values = dict(selected=prediction, **cached)
    scores = {
        name: summarize(validation["y"], p, validation["reference"], mapping)
        for name, p in values.items()
    }
    baseline = min(["ridge", "extra_trees"], key=lambda name: scores[name]["component_macro_mae"])
    control = scores[baseline]
    score = scores["selected"]
    advance = (
        chosen != "ridge10"
        and score["component_macro_mae"] < control["component_macro_mae"]
        and score["component_macro_spearman"] >= control["component_macro_spearman"] - 0.01
        and score["reference"]["macro_mae"] <= control["reference"]["macro_mae"] * 1.01
    )
    np.savez_compressed(root / "validation_predictions.npz", **values)
    write(
        root / "report.json",
        dict(
            schema="minimol_megascale_cv_v1",
            selected_method=chosen,
            cv_reports=aggregate,
            validation_reports=scores,
            validation_advance=bool(advance),
            cv_neural_fits=15,
            cv_ridge_fits=15,
            final_neural_fits=3 if chosen.startswith("residual") else 0,
            final_ridge_fits=0 if chosen == "ridge10" or chosen.startswith("residual") else 1,
            residual_parameters=13825,
            residual_ensemble_with_base_parameters=42077,
            preparation_seconds=prep_seconds,
            suite_seconds=time.monotonic() - tick,
            protocol_sha256=sha(CONFIG),
            selection_sha256=sha(root / "selection.json"),
            test_assessed=False,
            test_targets_read=False,
            release_promoted=False,
        ),
    )
    write(root / "completion.json", dict(status="COMPLETED_TRAIN_SELECTION_AND_FIXED_VALIDATION"))
    write(
        root / "manifest.json",
        dict(files={str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}),
    )
    print(
        json.dumps(
            dict(
                method=chosen,
                validation_advance=bool(advance),
                validation={
                    k: (v["component_macro_mae"], v["component_macro_spearman"])
                    for k, v in scores.items()
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
