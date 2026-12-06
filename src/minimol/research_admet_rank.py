"""Spearman-primary ADMET: TRAIN midrank targets, pairwise loss and ranking scores."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from torch import nn

from minimol import research_lipo as shared
from minimol.hub.core import cache_destination, environment, read_json, write_json
from minimol.tracking import sha256_file

SEEDS = shared.SEEDS
features, normalize, setup, artifact = shared.features, shared.normalize, shared.setup, shared.artifact


class Network(shared.Lipo):
    def logits(self, x):
        return self.net(x).squeeze(-1)

    def forward(self, x):
        return self.logits(x).sigmoid()


def code_pins():
    return dict(code_sha256=sha256_file(__file__), helper_code_sha256=sha256_file(shared.__file__))


def rank_targets(y):
    y = np.asarray(y, np.float64)
    if y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all():
        raise ValueError("finite nonempty TRAIN targets required")
    return ((rankdata(y, method="average") - .5) / len(y)).astype(np.float32)


def state_from_train(x, y):
    return dict(descriptor_mean=x[:, 2048:].mean(0).tolist(),
                descriptor_scale=np.maximum(x[:, 2048:].std(0), 1e-6).tolist(),
                train_rank_median=float(np.median(rank_targets(y))))


def metrics(y, score):
    y, score = np.asarray(y, np.float64), np.asarray(score, np.float64)
    if y.ndim != 1 or len(y) < 2 or y.shape != score.shape or not np.isfinite([y, score]).all():
        raise ValueError("aligned finite outcomes and ranking scores required")
    correlation = None
    if np.ptp(y) > 0 and np.ptp(score) > 0:
        value = float(spearmanr(y, score).statistic)
        correlation = value if np.isfinite(value) else None
    return dict(spearman=correlation)


def rank_loss(logits, targets, pair_weight):
    direction = (targets[:, None] - targets[None, :]).sign()
    mask = torch.triu(direction != 0, diagonal=1)
    margin = direction * (logits[:, None] - logits[None, :])
    pair = nn.functional.softplus(-margin[mask]).mean() if bool(mask.any()) else logits.sum() * 0
    return nn.functional.mse_loss(logits.sigmoid(), targets) + pair_weight * pair


def protocol(path):
    config = read_json(path)
    if config.get("schema") != "minimol_admet_rank_protocol_v1" or config["seeds"] != SEEDS:
        raise ValueError("frozen Spearman-primary ADMET protocol required")
    if any(config[key] != value for key, value in code_pins().items()):
        raise ValueError("frozen code/helper changed")
    if (config["selection"] != "validation_spearman_earliest_tie" or config["loss"] != "midrank_mse_plus_pairwise_logistic" or
            config["ensemble"] != "equal_rank_score_mean" or config["invalid_smiles_fallback"] != "fixed_train_rank_median"):
        raise ValueError("predeclared ranking selection/objective/fallback required")
    if not (1 <= config["epochs"] <= 160 and 1 <= config["batch"] <= 512 and
            1 <= config["max_seconds_per_fit"] <= 120 and 0 <= config["pair_weight"] <= 1):
        raise ValueError("bounded fitting protocol required")
    root = artifact(config["data"])
    if sha256_file(root / "report.json") != config["data_report_sha256"]:
        raise ValueError("data report changed")
    source = read_json(root / "report.json")
    if source["endpoint"] != config["endpoint"] or source["primary_metric"] != "spearman":
        raise ValueError("matched Spearman-primary source required")
    return config, root, source


def development(path):
    config, root, source = protocol(path)
    parts = []
    for split in ("train", "validation"):
        file = root / f"{split}.csv"
        if sha256_file(file) != source["files"][file.name]:
            raise ValueError("development input changed")
        frame = pd.read_csv(file)
        x, valid = features(frame.Drug.tolist())
        y = frame.Y.to_numpy(np.float64)
        if not valid.all() or not np.isfinite(y).all() or np.ptp(y) == 0:
            raise ValueError("valid varied finite development outcomes required")
        parts.append((x, y, frame))
    for column in ("canonical", "group"):
        if set(parts[0][2][column]) & set(parts[1][2][column]):
            raise ValueError("development identity/group overlap")
    return config, parts


def train(path, seed, out, device="cpu"):
    config, parts = development(path)
    if seed not in SEEDS:
        raise ValueError("predeclared seed required")
    out = cache_destination(out, "artifacts")
    setup(device)
    torch.manual_seed(seed)
    (x, y, _), (vx, vy, _) = parts
    state = state_from_train(x, y)
    nx, nvx = normalize(x, state), normalize(vx, state)
    tx, ty, tvx = [torch.as_tensor(a, device=device) for a in (nx, rank_targets(y), nvx)]
    model = Network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, weights = -float("inf"), 0, None
    history = []
    started = time.monotonic()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).to(device).split(config["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = rank_loss(model.logits(tx[indices]), ty[indices], config["pair_weight"])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = model(tvx).cpu().numpy()
        measured = metrics(vy, scores)
        history.append(dict(epoch=epoch, **measured))
        if measured["spearman"] is not None and measured["spearman"] > best:
            best, best_epoch = measured["spearman"], epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if time.monotonic() - started > config["max_seconds_per_fit"]:
            raise ValueError("fit exceeded frozen budget")
        if epoch >= config["min_epochs"] and epoch - best_epoch >= config["patience"]:
            break
    if weights is None:
        raise ValueError("no checkpoint with defined validation Spearman")
    out.mkdir(parents=True)
    torch.save(weights, out / "weights.pt")
    model.cpu().load_state_dict(weights)
    with torch.no_grad():
        scores = model(torch.from_numpy(nvx)).numpy()
    np.save(out / "validation_score.npy", scores, allow_pickle=False)
    write_json(out / "history.json", history)
    result = dict(schema="minimol_admet_rank_model_v1", seed=seed, protocol=config, state=state,
                  endpoint=config["endpoint"], parameters=sum(p.numel() for p in model.parameters()), device=device,
                  best_epoch=best_epoch, completed_epochs=epoch, fit_seconds=time.monotonic() - started,
                  validation=metrics(vy, scores), test_read=False,
                  files={n: sha256_file(out / n) for n in ["weights.pt", "history.json", "validation_score.npy"]},
                  runtime=environment(), rights="LOCAL_USE", **code_pins())
    write_json(out / "report.json", result)
    return result


def controls(path, out):
    config, parts = development(path)
    out = cache_destination(out, "artifacts")
    (x, y, _), (vx, vy, _) = parts
    state = state_from_train(x, y)
    nx, target = normalize(x, state), rank_targets(y)
    ridge = Ridge(alpha=10., solver="lsqr", tol=1e-7).fit(nx, target)
    forest = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2, max_features=.5,
                                 random_state=11, n_jobs=2).fit(nx, target)
    arrays = shared.forest_arrays(forest)
    error = float(np.max(np.abs(forest.predict(normalize(vx, state)) - shared.forest_predict(arrays, normalize(vx, state)))))
    if error > 1e-10:
        raise ValueError("numeric tree export parity failed")
    out.mkdir(parents=True)
    np.savez(out / "controls.npz", coefficient=ridge.coef_, intercept=np.array([ridge.intercept_]),
             train_fp=x[:, :2048], train_rank=target, **arrays)
    scores = control_predict(out / "controls.npz", vx, state)
    np.savez(out / "validation_score.npz", **scores)
    result = dict(schema="minimol_admet_rank_controls_v1", protocol=config, state=state,
                  endpoint=config["endpoint"], ridge_coefficients=2057, extra_trees=128,
                  forest_nodes=len(arrays["forest_left"]), exported_forest_max_error=error, test_read=False,
                  validation={name: metrics(vy, p) for name, p in scores.items()},
                  files={n: sha256_file(out / n) for n in ["controls.npz", "validation_score.npz"]},
                  rights="LOCAL_USE", **code_pins())
    write_json(out / "report.json", result)
    return result


def control_predict(file, x, state):
    nx = normalize(x, state)
    with np.load(file, allow_pickle=False) as arrays:
        ridge = nx @ arrays["coefficient"] + arrays["intercept"][0]
        forest = shared.forest_predict(arrays, nx)
        fp, labels = arrays["train_fp"], arrays["train_rank"]
    nearest = []
    for batch in np.array_split(x[:, :2048], max(1, (len(x) + 127) // 128)):
        intersection = batch @ fp.T
        union = batch.sum(1)[:, None] + fp.sum(1)[None, :] - intersection
        similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        selected = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
        nearest.extend(labels[selected].mean(1).tolist())
    return dict(ridge=ridge.astype(np.float64), extra_trees=forest, tanimoto5=np.array(nearest),
                constant=np.full(len(x), state["train_rank_median"]))


def load(run):
    root = artifact(run)
    result = read_json(root / "report.json")
    if result.get("schema") not in {"minimol_admet_rank_model_v1", "minimol_admet_rank_controls_v1"}:
        raise ValueError("Spearman ADMET model or controls required")
    if any(result[key] != value for key, value in code_pins().items()):
        raise ValueError("frozen runtime/helper changed")
    for name, pin in result["files"].items():
        if Path(name).name != name or sha256_file(root / name) != pin:
            raise ValueError("model artifact changed")
    model = None
    if result["schema"] == "minimol_admet_rank_model_v1":
        model = Network().eval()
        model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
    return root, result, model


def output(scores, valid, result):
    scores = np.asarray(scores, np.float64)
    scores[~valid] = result["state"]["train_rank_median"]
    return [dict(rank_score=float(v), valid_structure=bool(ok), fallback=None if ok else "fixed_train_rank_median",
                 endpoint=result["endpoint"], score_is_physical_value_or_probability=False)
            for v, ok in zip(scores, valid, strict=True)]


def predict(run, records):
    _, result, model = load(run)
    if model is None or not records or len(records) > 4096 or any(set(row) != {"smiles"} for row in records):
        raise ValueError("neural model and 1..4096 records with only smiles required")
    x, valid = features([row["smiles"] for row in records])
    with torch.no_grad():
        scores = model(torch.from_numpy(normalize(x, result["state"]))).numpy()
    return output(scores, valid, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("protocol")
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--out", required=True)
    control = commands.add_parser("controls")
    control.add_argument("protocol")
    control.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = train(args.protocol, args.seed, args.out, args.device) if args.command == "train" else controls(args.protocol, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
