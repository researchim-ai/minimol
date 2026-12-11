"""Same frozen scientific recipe, corrected append-only completion event (runner v2)."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import network
from minimol.lab_runtime import forest_arrays, numeric_predict
from minimol.protein_stability import metrics, select_development

CONFIG = Path("configs/research/protein_stability_v1.json")


def run():
    execution_path = Path("configs/research/protein_stability_runner_v2.json")
    execution = json.loads(execution_path.read_text())
    if (
        sha(__file__) != execution["runner_sha256"]
        or sha(CONFIG) != execution["base_protocol_sha256"]
    ):
        raise ValueError("execution amendment changed")
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen source/code changed")
    data = Path(c["out"])
    prepared = json.loads((data / "prepared.json").read_text())
    if prepared["protocol_sha256"] != sha(CONFIG):
        raise ValueError("protocol changed")
    for name, digest in prepared["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared payload changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise ValueError("GPU0 with2GiB available required")
    root = Path(execution["out"])
    root.mkdir(exist_ok=False)
    write(root / "status.json", dict(status="RUNNING"))
    torch.set_num_threads(2)
    x = np.load(data / "train_features.npy")
    y = np.load(data / "train_targets.npy")
    a = np.load(data / "train_assays.npy")
    vx = np.load(data / "validation_features.npy")
    vy = np.load(data / "validation_targets.npy")
    va = np.load(data / "validation_assays.npy")
    _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
    weights = (len(a) / (len(counts) * counts[inverse])).astype(np.float32)
    mean, scale = float(y.mean(dtype=np.float64)), float(y.std(dtype=np.float64))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("nonconstant TRAIN targets required")
    tx = torch.from_numpy(x).cuda()
    ty = torch.from_numpy(((y - mean) / scale).astype(np.float32)).cuda()
    tw = torch.from_numpy(weights).cuda()
    val = torch.from_numpy(vx).cuda()
    tick = time.monotonic()
    predictions = {}
    reports = {}
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        model = network().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=0.0001)
        for step in range(c["updates"]):
            if time.monotonic() - tick > c["wall_seconds"]:
                raise TimeoutError("bounded suite budget exceeded")
            ids = torch.randint(len(tx), (c["batch"],), device="cuda")
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = (((model(tx[ids]).squeeze(-1) - ty[ids]) ** 2) * tw[ids]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(part).squeeze(-1) for part in val.split(4096)]).cpu().numpy()
        pred = pred * scale + mean
        name = f"mlp_seed{seed}"
        predictions[name] = pred
        reports[name] = metrics(vy, pred, va)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, root / f"{name}.pt")
    predictions["mlp_mean"] = np.mean(list(predictions.values()), axis=0)
    reports["mlp_mean"] = metrics(vy, predictions["mlp_mean"], va)
    parameters = sum(p.numel() for p in model.parameters())
    for name, control in [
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
        control.fit(x, y, sample_weight=weights)
        predictions[name] = control.predict(vx)
        reports[name] = metrics(vy, predictions[name], va)
        arrays = (
            dict(coefficient=control.coef_, intercept=np.asarray(control.intercept_))
            if name == "ridge"
            else forest_arrays(control, False)
        )
        arrays.update(mean=np.zeros(x.shape[1]), scale=np.ones(x.shape[1]))
        replay = numeric_predict(arrays, vx, "linear" if name == "ridge" else "extra_trees", False)
        if not np.allclose(replay, predictions[name], rtol=1e-5, atol=1e-5):
            raise ValueError("portable control replay mismatch")
        np.savez_compressed(root / f"{name}.npz", **arrays)
    # TRAIN-only constant control, no count shortcut for mostly single-substitution data.
    predictions["train_mean"] = np.full(len(vy), np.average(y, weights=weights))
    reports["train_mean"] = metrics(vy, predictions["train_mean"], va)
    np.savez_compressed(root / "validation_predictions.npz", **predictions)
    write(
        root / "report.json",
        dict(
            schema="minimol_stability_development_v1",
            execution_amendment_sha256=sha(execution_path),
            parameters_single=parameters,
            reports=reports,
            selected_development_method=select_development(reports),
            target_mean=mean,
            target_scale=scale,
            seconds=time.monotonic() - tick,
            protocol_sha256=sha(CONFIG),
            prepared_sha256=sha(data / "prepared.json"),
            test_assessed=False,
            release_promoted=False,
            output_units="ProteinGym processed ddG_ML_float score; higher means more stable",
            weights_license="Apache-2.0",
            source_notice="LICENSES/Protein_Stability_v1.md",
        ),
    )
    write(root / "completion.json", dict(status="COMPLETED_DEVELOPMENT_ONLY"))
    write(
        root / "manifest.json",
        dict(
            protocol_sha256=sha(CONFIG),
            prepared_sha256=sha(data / "prepared.json"),
            files={p.name: sha(p) for p in root.iterdir() if p.is_file()},
        ),
    )
    print(json.dumps({key: r["macro_spearman"] for key, r in reports.items()}), flush=True)


if __name__ == "__main__":
    run()
