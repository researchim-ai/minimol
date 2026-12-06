"""Bounded three-seed CYP binary training and two matched controls;VAL-only selection."""

import argparse
import time

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from torch import nn

from minimol import cyp_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_cyp_data import load
from minimol.tracking import sha256_file


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if (
        y.ndim != 1
        or y.shape != p.shape
        or set(np.unique(y)) != {0.0, 1.0}
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("aligned both-class labels and finite probabilities required")
    return dict(
        auroc=float(roc_auc_score(y, p)),
        average_precision=float(average_precision_score(y, p)),
        brier=float(np.square(y - p).mean()),
        log_loss=float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
    )


def protocol(config):
    c = read_json(config)
    if (
        c["schema"] != "minimol_cyp_training_protocol_v1"
        or c["endpoints"] != native.ENDPOINTS
        or c["seeds"] != native.SEEDS
    ):
        raise ValueError("six fixed endpoints/three fresh seeds required")
    fixed = dict(
        epochs=60,
        min_epochs=20,
        patience=12,
        batch=1024,
        lr=0.001,
        weight_decay=0.001,
        max_seconds_per_fit=120,
    )
    if any(c[k] != v for k, v in fixed.items()):
        raise ValueError("fixed bounded CYP recipe required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("CYP training dependency changed")
    return c


def setup(device):
    torch.set_num_threads(2)
    if device == "cuda:0":
        torch.cuda.set_per_process_memory_fraction(0.35, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif device != "cpu":
        raise ValueError("CPU/GPU0 only")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def train_endpoint(config, endpoint, out, device="cpu"):
    c = protocol(config)
    if endpoint not in native.ENDPOINTS:
        raise ValueError("fixed CYP endpoint required")
    r, parts = load(c["data"], endpoint)
    x, y, f = parts["train"]
    vx, vy, vf = parts["validation"]
    state = native.normalization(x, y)
    nx = native.normalize(x, state)
    nv = native.normalize(vx, state)
    primary = r["primary"]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    write_json(out / "normalization.json", state)
    started = time.monotonic()
    logistic = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=11).fit(
        nx, y
    )
    forest = ExtraTreesClassifier(
        n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=11, n_jobs=2
    ).fit(nx, y)
    controls = native.forest_arrays(forest) | dict(
        coefficient=logistic.coef_[0], intercept=logistic.intercept_[0]
    )
    np.savez_compressed(out / "controls.npz", **controls)
    cp = native.control_predictions(controls, nv)
    parity = max(
        float(np.max(np.abs(cp["logistic"] - logistic.predict_proba(nv)[:, 1]))),
        float(np.max(np.abs(cp["extra_trees"] - forest.predict_proba(nv)[:, 1]))),
    )
    if parity > 1e-10:
        raise ValueError("portable numeric control export mismatch")
    controls_seconds = time.monotonic() - started
    control_scores = {name: metrics(vy, p) for name, p in cp.items()}
    selected = max(["logistic", "extra_trees"], key=lambda name: control_scores[name][primary])
    setup(device)
    tx, ty = [torch.as_tensor(a, device=device) for a in [nx, y.astype(np.float32)]]
    predictions = {**cp, "train_prior": np.full(len(vy), state["train_positive_prior"])}
    models = []
    for seed in native.SEEDS:
        torch.manual_seed(seed)
        net = native.Network().to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        rng = torch.Generator().manual_seed(seed)
        best = -float("inf")
        best_epoch = 0
        best_state = None
        history = []
        steps = 0
        fit_start = time.monotonic()
        complete = True
        for epoch in range(1, c["epochs"] + 1):
            net.train()
            for idx in torch.randperm(len(x), generator=rng).split(c["batch"]):
                index = idx.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(net(tx[index]), ty[index])
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite CYP loss")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            p = native.probabilities(net, nv, state, device=device)
            score = metrics(vy, p)
            history.append(dict(epoch=epoch, **score))
            if score[primary] > best:
                best = score[primary]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if time.monotonic() - fit_start > c["max_seconds_per_fit"]:
                complete = False
                break
            if epoch >= c["min_epochs"] and epoch - best_epoch >= c["patience"]:
                break
        fit_seconds = time.monotonic() - fit_start
        folder = out / f"seed{seed}"
        folder.mkdir()
        torch.save(best_state, folder / "weights.pt")
        write_json(folder / "history.json", history)
        net.cpu().load_state_dict(best_state)
        pred = native.probabilities(net, nv, state)
        predictions[f"seed{seed}"] = pred
        card = dict(
            schema="minimol_cyp_binary_model_v1",
            status="COMPLETED_FIXED_RECIPE" if complete else "INCOMPLETE_BUDGET_STOP",
            endpoint=endpoint,
            seed=seed,
            parameters=sum(p.numel() for p in net.parameters()),
            primary=primary,
            completed_epochs=epoch,
            best_epoch=best_epoch,
            optimizer_steps=steps,
            fit_seconds=fit_seconds,
            validation=metrics(vy, pred),
            fresh_initialization=True,
            test_targets_read=False,
            files={p.name: sha256_file(p) for p in folder.iterdir()},
        )
        write_json(folder / "report.json", card)
        models.append(card)
        print(endpoint, seed, card["status"], best_epoch, card["validation"][primary], flush=True)
        if not complete:
            break
    if len(models) == 3:
        predictions["ensemble"] = np.mean([predictions[f"seed{s}"] for s in native.SEEDS], axis=0)
    np.savez_compressed(
        out / "validation_predictions.npz", record_id=vf.record_id.to_numpy(str), **predictions
    )
    result = dict(
        schema="minimol_cyp_endpoint_training_v1",
        status="COMPLETED_THREE_SEEDS_AND_CONTROLS"
        if len(models) == 3 and all(m["status"] == "COMPLETED_FIXED_RECIPE" for m in models)
        else "INCOMPLETE_NO_TEST_ALLOWED",
        endpoint=endpoint,
        data=c["data"],
        data_endpoint_report_sha256=sha256_file(WORKSPACE / c["data"] / endpoint / "report.json"),
        protocol_sha256=sha256_file(config),
        primary=primary,
        selected_control=selected,
        controls_validation=control_scores,
        controls_export_max_error=parity,
        controls_seconds=controls_seconds,
        forest_nodes=len(controls["forest_left"]),
        models=models,
        validation={name: metrics(vy, p) for name, p in predictions.items()},
        test_targets_read=False,
        source_license="CC-BY-4.0 publisher declaration",
        device=device,
        automatic_publication=False,
        files={str(p.relative_to(out)): sha256_file(p) for p in out.rglob("*") if p.is_file()},
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--endpoint", choices=native.ENDPOINTS, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    args = p.parse_args(argv)
    train_endpoint(args.config, args.endpoint, args.out, args.device)


if __name__ == "__main__":
    main()
