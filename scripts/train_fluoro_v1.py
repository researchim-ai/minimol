"""One fixed bounded shared GFP rank fit, matched controls and a frozen cold-protein assessment."""

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import CONFIG, SOURCE, selected_table
from minimol.fluoro_model import network


def metrics(y, p, assays):
    result = {
        str(a): float(spearmanr(y[assays == a], p[assays == a]).statistic)
        for a in np.unique(assays)
    }
    if not np.isfinite(list(result.values())).all():
        raise ValueError("nonfinite per-assay Spearman")
    return dict(per_assay_spearman=result, macro_spearman=float(np.mean(list(result.values()))))


def prediction(net, x, device):
    values = []
    net.eval()
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            values.append(
                net(
                    torch.from_numpy(np.asarray(x[start : start + 2048], dtype=np.float32)).to(
                        device
                    )
                )
                .squeeze(-1)
                .cpu()
                .numpy()
            )
    return np.concatenate(values)


def run(data, out):
    c = json.loads(CONFIG.read_text())
    data = Path(data)
    out = Path(out)
    prepared = json.loads((data / "report.json").read_text())
    if prepared["protocol_sha256"] != sha(CONFIG):
        raise ValueError("prepared protocol changed")
    for name, digest in prepared["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared data changed")
    for path, digest in prepared["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("prepared source changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise ValueError("explicit GPU0 with2GiB free required")
    source_hashes = {
        p: sha(p)
        for p in [
            __file__,
            "src/minimol/fluoro_model.py",
            "src/minimol/fluoro_data.py",
            str(CONFIG),
        ]
    }
    out.mkdir(parents=True, exist_ok=False)
    write(out / "status.json", dict(status="RUNNING"))
    torch.set_num_threads(2)
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    tx = np.load(data / "train_features.npy")
    vx = np.load(data / "validation_features.npy")
    cx = np.load(data / "cold_features.npy")
    ty = np.load(data / "train_targets.npy")
    vy = np.load(data / "validation_raw_targets.npy")
    ta = np.load(data / "train_assays.npy")
    va = np.load(data / "validation_assays.npy")
    mean = tx.mean(0)
    scale = tx.std(0)
    scale[scale < 1e-6] = 1
    nt = (tx - mean) / scale
    nv = (vx - mean) / scale
    nc = (cx - mean) / scale
    start = time.monotonic()
    with threadpool_limits(limits=2):
        ridge = Ridge(alpha=10, solver="lsqr", tol=1e-4, max_iter=500).fit(nt, ty)
        trees = ExtraTreesRegressor(
            n_estimators=64,
            max_depth=12,
            min_samples_leaf=8,
            max_features=0.5,
            n_jobs=2,
            random_state=11,
        ).fit(nt, ty)
    controls_seconds = time.monotonic() - start
    val = {
        "negative_mutation_count": -vx[:, -5],
        "ridge": ridge.predict(nv),
        "extra_trees": trees.predict(nv),
    }
    cold = {
        "negative_mutation_count": -cx[:, -5],
        "ridge": ridge.predict(nc),
        "extra_trees": trees.predict(nc),
    }
    device = "cuda:0"
    net = network().to(device)
    parameters = sum(p.numel() for p in net.parameters())
    if parameters != c["parameters"]:
        raise ValueError("frozen model size differs")
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    groups = [np.flatnonzero(ta == a) for a in np.unique(ta)]
    history = []
    best = -np.inf
    state = None
    best_step = 0
    tick = time.monotonic()
    completed_updates = 0
    for step in range(1, c["max_steps"] + 1):
        if time.monotonic() - tick > c["fit_seconds"]:
            break
        ids = np.concatenate(
            [rng.choice(g, c["batch"] // len(groups), replace=True) for g in groups]
        )
        net.train()
        opt.zero_grad(set_to_none=True)
        x = torch.from_numpy(nt[ids]).to(device)
        y = torch.from_numpy(ty[ids]).to(device)
        loss = torch.nn.functional.mse_loss(net(x).squeeze(-1), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        completed_updates = step
        if step % c["eval_every"] == 0 or step == c["max_steps"]:
            p = prediction(net, nv, device)
            score = metrics(vy, p, va)
            history.append(dict(step=step, loss=float(loss.detach()), **score))
            if score["macro_spearman"] > best:
                best = score["macro_spearman"]
                state = copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()})
                best_step = step
    fit_elapsed = time.monotonic() - tick
    if state is None:
        raise ValueError("budget did not permit a validation checkpoint")
    net.load_state_dict(state)
    val["neural"] = prediction(net, nv, device)
    cold["neural"] = prediction(net, nc, device)
    torch.save(state, out / "weights.pt")
    np.savez_compressed(out / "normalization.npz", mean=mean, scale=scale)
    np.savez_compressed(out / "cold_predictions.npz", **cold)
    np.savez_compressed(out / "validation_predictions.npz", **val)
    # All method predictions and selected weights precede requesting cold-protein numeric targets.
    prediction_pin = sha(out / "cold_predictions.npz")
    cold_rows = json.loads((data / "cold_rows.json").read_text())
    sources = json.loads((SOURCE / "downloads.json").read_text())["files"]
    for r in sources:
        if sha(r["path"]) != r["sha256"]:
            raise ValueError("cold source changed")
    labels = selected_table(
        [r["path"] for r in sources], [c["cold_assay"]], ["DMS_id", "mutant", "DMS_score"]
    )
    mapping = {r.mutant: float(r.DMS_score) for r in labels.itertuples()}
    cy = np.array([mapping[r["mutant"]] for r in cold_rows])
    if not np.isfinite(cy).all() or sha(out / "cold_predictions.npz") != prediction_pin:
        raise ValueError("cold labels or prediction identity failed")
    cold_scores = {name: float(spearmanr(cy, p).statistic) for name, p in cold.items()}
    validation = {name: metrics(vy, p, va) for name, p in val.items()}
    winner = max(validation, key=lambda name: validation[name]["macro_spearman"])
    if any(sha(p) != digest for p, digest in source_hashes.items()):
        raise ValueError("frozen training source changed")
    write(out / "history.json", history)
    bundle = out / "bundle"
    bundle.mkdir()
    for name in ["weights.pt", "normalization.npz"]:
        shutil.copyfile(out / name, bundle / name)
    shutil.copyfile("LICENSE-WEIGHTS", bundle / "LICENSE-WEIGHTS")
    shutil.copyfile(c["source_terms"], bundle / "SOURCE_NOTICE.md")
    references = {k: v["target_seq"] for k, v in c["assays"].items()}
    write(
        bundle / "model.json",
        dict(
            schema="minimol_fluoro_model_v1",
            parameters=parameters,
            references=references,
            cold_assay=c["cold_assay"],
            runtime_sha256=sha("src/minimol/fluoro_model.py"),
            files={p.name: sha(p) for p in bundle.iterdir() if p.is_file()},
        ),
    )
    report = dict(
        status="COMPLETE_BOUNDED_FLUORESCENCE_TRANSFER_PILOT",
        parameters=parameters,
        best_step=best_step,
        updates_completed=completed_updates,
        fit_seconds=fit_elapsed,
        controls_seconds=controls_seconds,
        validation=validation,
        validation_selected_method=winner,
        cold_spearman=cold_scores,
        cold_prediction_sha256_before_label_request=prediction_pin,
        independent_test=False,
        heldout_family=False,
        cold_used_for_selection=False,
        pretrained_or_teacher_weights=False,
        source_sha256=source_hashes,
        protocol_sha256=sha(CONFIG),
        data_report_sha256=sha(data / "report.json"),
    )
    write(out / "report.json", report)
    (out / "status.json").unlink()
    write(out / "status.json", dict(status="COMPLETE"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="artifacts/fluoro_transfer_v1/data")
    p.add_argument("--out", default="artifacts/fluoro_transfer_v1/run")
    a = p.parse_args()
    run(a.data, a.out)
