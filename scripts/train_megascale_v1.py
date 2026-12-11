"""Fixed fresh-cohort neural/Ridge/ExtraTrees development fit; TEST stays input-only."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import feature
from minimol.fluoro_projection import physical
from minimol.lab_runtime import forest_arrays, numeric_predict
from minimol.megascale_training import components, select, summarize, weights
from minimol.stability_candidates import additive_network, site_features

CONFIG = Path("configs/research/megascale_training_v1.json")


def inputs(path, role, lock):
    rows = pq.read_table(path).to_pylist()
    n = len(rows)
    dense = np.empty((n, 601), np.float32)
    site = np.empty((n, 2, 182), np.float32)
    mask = np.empty((n, 2), np.float32)
    for i, row in enumerate(rows):
        key = row["reference_id"]
        if lock["roles"][key] != role or not np.isfinite(row["ddg_score"]):
            raise ValueError("finite targets and exact frozen cohort required")
        reference = lock["references"][key]["reference"]
        dense[i] = feature(reference, row["variant"])
        site[i], mask[i] = site_features(reference, row["variant"])
        if int(mask[i].sum()) != row["mutation_count"]:
            raise ValueError("mutation count mismatch")
    return dict(
        x=physical(dense),
        site=site,
        mask=mask,
        y=np.array([r["ddg_score"] for r in rows], np.float64),
        reference=np.array([r["reference_id"] for r in rows]),
        count=np.array([r["mutation_count"] for r in rows]),
    )


def controls(root, train, val, w, c):
    predictions = {}
    tick = time.monotonic()
    for name, estimator in [
        ("ridge", Ridge(alpha=10)),
        (
            "extra_trees",
            ExtraTreesRegressor(
                n_estimators=64,
                max_depth=12,
                min_samples_leaf=8,
                max_features=0.5,
                n_jobs=2,
                random_state=11,
            ),
        ),
    ]:
        print(json.dumps(dict(stage="CONTROL_STARTED", method=name)), flush=True)
        with threadpool_limits(limits=2):
            estimator.fit(train["x"], train["y"], sample_weight=w)
            prediction = estimator.predict(val["x"])
        arrays = (
            dict(coefficient=estimator.coef_, intercept=np.asarray(estimator.intercept_))
            if name == "ridge"
            else forest_arrays(estimator, False)
        )
        arrays.update(mean=np.zeros(601), scale=np.ones(601))
        replay = numeric_predict(
            arrays, val["x"], "linear" if name == "ridge" else "extra_trees", False
        )
        if not np.allclose(replay, prediction, rtol=1e-5, atol=1e-5):
            raise ValueError("portable control replay mismatch")
        np.savez_compressed(root / f"{name}.npz", **arrays)
        predictions[name] = prediction
        print(
            json.dumps(
                dict(stage="CONTROL_COMPLETED", method=name, seconds=time.monotonic() - tick)
            ),
            flush=True,
        )
        if time.monotonic() - tick > c["wall_seconds"]:
            raise TimeoutError("control suite budget exceeded")
    return predictions


def run():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"fixed MegaScale recipe/input changed:{path}")
    if (
        c["seeds"] != [11, 29, 47]
        or not torch.cuda.is_available()
        or torch.cuda.mem_get_info()[0] < 2 * 1024**3
    ):
        raise ValueError("fixed3seeds andGPU0 with2GiB available required")
    verification = json.loads(Path(c["data_verification"]).read_text())
    if verification["status"] != "PASS":
        raise ValueError("independently verified data required")
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "started.json", dict(status="RUNNING", protocol_sha256=sha(CONFIG)))
    lock = json.loads(Path(c["split_lock"]).read_text())
    component_map = components(lock)
    torch.set_num_threads(2)
    prep_tick = time.monotonic()
    train = inputs(c["train"], "train", lock)
    val = inputs(c["validation"], "validation", lock)
    if len(train["y"]) != 223085 or len(val["y"]) != 14651:
        raise ValueError("exact fresh TRAIN/validation sizes required")
    w = weights(train["reference"], component_map)
    mean = float(np.average(train["y"], weights=w))
    scale = float(np.sqrt(np.average((train["y"] - mean) ** 2, weights=w)))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("finite positive TRAIN-only scale required")
    preparation_seconds = time.monotonic() - prep_tick
    gpu_site = torch.from_numpy(train["site"]).cuda()
    gpu_mask = torch.from_numpy(train["mask"]).cuda()
    target = torch.from_numpy((train["y"] / scale).astype(np.float32)).cuda()
    weight = torch.from_numpy(w).cuda()
    vx = torch.from_numpy(val["site"]).cuda()
    vm = torch.from_numpy(val["mask"]).cuda()
    predictions = {}
    tick = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(controls, root, train, val, w, c)
        for seed in c["seeds"]:
            torch.manual_seed(seed)
            model = additive_network().cuda()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=c["learning_rate"], weight_decay=0.0001
            )
            for step in range(c["updates"]):
                if time.monotonic() - tick > c["wall_seconds"]:
                    raise TimeoutError("fixed-update neural budget exceeded")
                ids = torch.randint(len(target), (c["batch"],), device="cuda")
                model.train()
                optimizer.zero_grad(set_to_none=True)
                pred = model(gpu_site[ids], gpu_mask[ids])
                loss = (((pred - target[ids]) ** 2) * weight[ids]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
            model.eval()
            parts = []
            with torch.inference_mode():
                for start in range(0, len(val["y"]), 4096):
                    parts.append(
                        model(vx[start : start + 4096], vm[start : start + 4096]).cpu().numpy()
                    )
            predictions[f"additive_seed{seed}"] = np.concatenate(parts) * scale
            torch.save(
                {k: v.cpu() for k, v in model.state_dict().items()},
                root / f"additive_seed{seed}.pt",
            )
            print(
                json.dumps(
                    dict(stage="NEURAL_COMPLETED", seed=seed, seconds=time.monotonic() - tick)
                ),
                flush=True,
            )
        predictions.update(future.result())
    if time.monotonic() - tick > c["wall_seconds"]:
        raise TimeoutError("whole fixed suite budget exceeded")
    predictions["additive_mean"] = np.mean(
        [predictions[f"additive_seed{s}"] for s in c["seeds"]], axis=0
    )
    predictions["router"] = np.where(
        val["count"] == 1, predictions["additive_mean"], predictions["ridge"]
    )
    # TRAIN-only weighted mean, no calibration on validation.
    predictions["train_mean"] = np.full(len(val["y"]), mean)
    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("all fixed predictions must be finite")
    reports = {
        name: summarize(val["y"], p, val["reference"], component_map)
        for name, p in predictions.items()
    }
    selected = select(reports)
    np.savez_compressed(root / "validation_predictions.npz", **predictions)
    write(
        root / "report.json",
        dict(
            schema="minimol_megascale_training_v1",
            reports=reports,
            selection=selected,
            by_mutation_count={
                str(k): {
                    name: summarize(
                        val["y"][val["count"] == k],
                        p[val["count"] == k],
                        val["reference"][val["count"] == k],
                        component_map,
                    )
                    for name, p in predictions.items()
                }
                for k in sorted(set(val["count"]))
            },
            train_weighted_mean=mean,
            train_scale=scale,
            weighting="Equal components, equal references inside each component, equal rows inside reference",
            parameters_per_neural=31745,
            neural_fits=3,
            control_fits=2,
            seeds=c["seeds"],
            updates=c["updates"],
            batch=c["batch"],
            gpu=torch.cuda.get_device_name(0),
            preparation_seconds=preparation_seconds,
            suite_seconds=time.monotonic() - tick,
            protocol_sha256=sha(CONFIG),
            test_targets_read=False,
            test_assessed=False,
            previous_weights_used=False,
            release_promoted=False,
            source_notice="LICENSES/MegaScale_Expansion_v1.md",
            weights_license="Apache-2.0",
        ),
    )
    write(root / "completion.json", dict(status="COMPLETED_DEVELOPMENT_ONLY"))
    write(
        root / "manifest.json", dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    )
    print(
        json.dumps(
            dict(
                selection=selected,
                metrics={
                    name: (v["component_macro_mae"], v["component_macro_spearman"])
                    for name, v in reports.items()
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
