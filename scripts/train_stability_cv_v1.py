"""Five protein-group folds inside original TRAIN; frozen router, no validation/TEST arrays."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.lab_runtime import numeric_predict
from minimol.protein_stability import metrics
from minimol.stability_candidates import additive_network, site_features
from minimol.stability_cv import gate, route, train_folds

CONFIG = Path("configs/research/stability_cv_v1.json")


def run():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"frozen CV inputs/runtime changed: {path}")
    if c["folds"] != 5 or c["seeds"] != [11, 29, 47]:
        raise ValueError("five folds, three fixed seeds required")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise ValueError("GPU0 with2GiB available required")
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "started.json", dict(protocol_sha256=sha(CONFIG), status="RUNNING"))
    data = Path(c["data"])
    assays = np.load(data / "train_assays.npy")
    lock = json.loads((data / "split_lock.json").read_text())
    assignments = train_folds(lock, set(assays), c["folds"])
    folds = np.array([assignments[key] for key in assays])
    write(root / "fold_lock.json", dict(assignments=assignments, protocol_sha256=sha(CONFIG)))
    # Only original TRAIN arrays are admitted; fold membership persists before target loading.
    y = np.load(data / "train_targets.npy")
    x = np.load(data / "train_features.npy")
    rows = json.loads((data / "train_rows.json").read_text())
    if len(y) != c["expected_rows"] or len(rows) != len(y) or len(assays) != len(y):
        raise ValueError("original TRAIN cohort required")
    sites, masks, counts = [], [], []
    for i, row in enumerate(rows):
        if row["assay"] != assays[i] or lock["roles"][row["assay"]] != "train":
            raise ValueError("original TRAIN row alignment mismatch")
        ref = lock["assays"][row["assay"]]["target_seq"]
        seq, _ = reconstruct(ref, row["mutant"])
        site, mask = site_features(ref, seq)
        sites.append(site)
        masks.append(mask)
        counts.append(row["mutation_count"])
    counts = np.asarray(counts)
    site = torch.from_numpy(np.stack(sites)).cuda()
    mask = torch.from_numpy(np.stack(masks)).cuda()
    torch.set_num_threads(2)
    predictions = {name: np.full(len(y), np.nan) for name in ["ridge", "additive_mean", "router"]}
    for seed in c["seeds"]:
        predictions[f"additive_seed{seed}"] = np.full(len(y), np.nan)
    fold_reports = []
    tick = time.monotonic()
    for heldout in range(c["folds"]):
        out = root / f"fold{heldout}"
        out.mkdir()
        train = folds != heldout
        valid = ~train
        train_ids = np.flatnonzero(train)
        valid_ids = np.flatnonzero(valid)
        _, inverse, n = np.unique(assays[train], return_inverse=True, return_counts=True)
        weights = (len(train_ids) / (len(n) * n[inverse])).astype(np.float32)
        with threadpool_limits(limits=2):
            ridge = Ridge(alpha=10).fit(x[train], y[train], sample_weight=weights)
        linear = dict(
            coefficient=ridge.coef_,
            intercept=np.asarray(ridge.intercept_),
            mean=np.zeros(601),
            scale=np.ones(601),
        )
        np.savez_compressed(out / "ridge.npz", **linear)
        values = numeric_predict(linear, x[valid], "linear", False).astype(np.float32)
        if not np.allclose(values, ridge.predict(x[valid]), rtol=1e-5, atol=1e-5):
            raise ValueError("fold-specific Ridge export replay failed")
        predictions["ridge"][valid] = values
        scale = float(y[train].std(dtype=np.float64))
        if not np.isfinite(scale) or scale < 1e-6:
            raise ValueError("finite TRAIN-fold scale required")
        target = torch.from_numpy((y[train] / scale).astype(np.float32)).cuda()
        weight = torch.from_numpy(weights).cuda()
        train_gpu = torch.from_numpy(train_ids).cuda()
        valid_gpu = torch.from_numpy(valid_ids).cuda()
        for seed in c["seeds"]:
            torch.manual_seed(seed)
            model = additive_network().cuda()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=c["learning_rate"], weight_decay=0.0001
            )
            for step in range(c["updates"]):
                if time.monotonic() - tick > c["wall_seconds"]:
                    raise TimeoutError("bounded CV budget exceeded")
                local = torch.randint(len(train_ids), (c["batch"],), device="cuda")
                ids = train_gpu[local]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                pred = model(site[ids], mask[ids])
                loss = (((pred - target[local]) ** 2) * weight[local]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
            model.eval()
            parts = []
            with torch.inference_mode():
                for ids in valid_gpu.split(4096):
                    parts.append(model(site[ids], mask[ids]).cpu().numpy())
            predictions[f"additive_seed{seed}"][valid] = np.concatenate(parts) * scale
            torch.save(
                {k: v.cpu() for k, v in model.state_dict().items()}, out / f"additive_seed{seed}.pt"
            )
        mean = np.mean([predictions[f"additive_seed{s}"][valid] for s in c["seeds"]], axis=0)
        predictions["additive_mean"][valid] = mean
        predictions["router"][valid] = route(mean, predictions["ridge"][valid], counts[valid])
        report = {
            name: metrics(y[valid], p[valid], assays[valid]) for name, p in predictions.items()
        }
        fold_reports.append(report)
        write(
            out / "report.json",
            dict(
                reports=report,
                scale=scale,
                train_assays=sorted(set(assays[train])),
                heldout_assays=sorted(set(assays[valid])),
                train_rows=int(train.sum()),
                heldout_rows=int(valid.sum()),
            ),
        )
        print(
            json.dumps(
                dict(
                    fold=heldout,
                    ridge_mae=report["ridge"]["macro_mae"],
                    router_mae=report["router"]["macro_mae"],
                )
            ),
            flush=True,
        )
    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("each original TRAIN row must receive one out-of-fold prediction")
    np.savez_compressed(root / "oof_predictions.npz", **predictions)
    aggregate = {name: metrics(y, p, assays) for name, p in predictions.items()}
    result = gate(aggregate, fold_reports, c["rho_tolerance"])
    write(
        root / "report.json",
        dict(
            schema="minimol_stability_train_cv_v1",
            aggregate=aggregate,
            gate=result,
            by_mutation_count={
                str(k): {
                    name: metrics(y[counts == k], p[counts == k], assays[counts == k])
                    for name, p in predictions.items()
                }
                for k in sorted(set(counts))
            },
            protocol_sha256=sha(CONFIG),
            fold_lock_sha256=sha(root / "fold_lock.json"),
            neural_fits=c["folds"] * len(c["seeds"]),
            ridge_fits=c["folds"],
            original_validation_arrays_read=False,
            test_assessed=False,
            seconds=time.monotonic() - tick,
            gpu=torch.cuda.get_device_name(0),
            note="Development cross-validation of a previously proposed rule; not independent confirmation. Fold training sets overlap.",
        ),
    )
    write(root / "completion.json", dict(status="COMPLETED_TRAIN_ONLY_CV"))
    write(
        root / "manifest.json",
        dict(files={str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}),
    )
    print(
        json.dumps(
            dict(
                gate=result,
                macro={
                    name: (p["macro_mae"], p["macro_spearman"]) for name, p in aggregate.items()
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
