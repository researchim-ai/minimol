"""Bounded compact Solv regression screen and fixed third-seed confirmation."""

import argparse
import copy
import json
import time

import numpy as np
import torch
from rdkit import rdBase
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from torch import nn

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_b3db_screen import Model, batch, representation
from minimol.research_lipo import features, forest_arrays, forest_predict, setup
from minimol.research_rights import check
from minimol.research_solv_data import load
from minimol.tracking import sha256_file


class Solv(Model):
    def __init__(self, family, size):
        super().__init__(family, size)
        self.output[-1] = nn.Linear(self.output[-1].in_features, 1)

    def forward(self, x, graph=None):
        return super().forward(x, graph).squeeze(1)


def protocol(config_path):
    config = read_json(config_path)
    if config.get("schema") != "minimol_solv_screen_config_v1" or config["endpoint"] != "solubility_aqsoldb":
        raise ValueError("frozen Solv protocol required")
    if config["seeds"] != [11, 29] or config["families"] != ["count_mlp", "stereo_dmpnn"] or config["sizes"] != ["small", "large"]:
        raise ValueError("fixed eight-candidate architecture screen required")
    if (config["fit_seconds"] != 90 or config["confirmation_seconds"] != 180 or config["batch"] != 64
            or config["epochs"] != 160 or config["loss"] != "l1_train_standardized_target"):
        raise ValueError("fixed bounded MAE recipe required")
    for path, digest in config["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError(f"frozen runtime changed: {path}")
    if sha256_file(WORKSPACE / config["data"] / "report.json") != config["data_report_sha256"]:
        raise ValueError("Solv data contract changed")
    check(dict(config=str(config_path)))
    return config


def development(config):
    report, parts = load(config["data"])
    arrays, graphs = {}, {}
    for role, frame in parts.items():
        arrays[role], graphs[role] = representation(frame.canonical.tolist())
        if not np.isfinite(frame.Y.to_numpy(float)).all():
            raise ValueError("finite targets required")
    mean = arrays["train"][:, 2048:].mean(0)
    scale = np.maximum(arrays["train"][:, 2048:].std(0), 1e-6)
    y = parts["train"].Y.to_numpy(np.float64)
    state = dict(descriptor_mean=mean.tolist(), descriptor_scale=scale.tolist(),
                 target_mean=float(y.mean()), target_scale=max(float(y.std()), 1e-6), train_median=float(np.median(y)))
    for x in arrays.values():
        x[:, 2048:] = np.clip((x[:, 2048:] - mean) / scale, -10, 10)
    return report, parts, arrays, graphs, state


def normalize(x, state):
    x = x.copy()
    x[:, 2048:] = np.clip((x[:, 2048:] - np.array(state["descriptor_mean"], np.float32)) /
                          np.array(state["descriptor_scale"], np.float32), -10, 10)
    return x


def prediction(model, x, graphs, device, state):
    model.eval()
    with torch.no_grad():
        values = torch.cat([batch(model, x, graphs, np.arange(i, min(i + 64, len(x))), device).cpu()
                            for i in range(0, len(x), 64)]).numpy().astype(np.float64)
    return values * state["target_scale"] + state["target_mean"]


def fit(family, size, seed, parts, x, graphs, state, seconds, device):
    torch.manual_seed(seed)
    model = Solv(family, size).to(device)
    if sum(p.numel() for p in model.parameters()) > 1_500_000:
        raise ValueError("model exceeds parameter cap")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    target = ((parts["train"].Y.to_numpy(float) - state["target_mean"]) / state["target_scale"]).astype(np.float32)
    truth = parts["validation"].Y.to_numpy(float)
    rng, history = np.random.default_rng(seed), []
    best, best_score, stale = None, float("inf"), 0
    start, stop = time.monotonic(), "epoch_cap"
    for epoch in range(160):
        model.train()
        order = rng.permutation(len(target))
        complete = True
        for offset in range(0, len(target), 64):
            if time.monotonic() - start >= seconds:
                complete = False
                break
            ids = order[offset:offset + 64]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(batch(model, x["train"], graphs["train"], ids, device),
                                         torch.from_numpy(target[ids]).to(device))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        if not complete:
            stop = "fit_time_cap"
            break
        values = prediction(model, x["validation"], graphs["validation"], device, state)
        score = metrics(truth, values)
        history.append(dict(epoch=epoch + 1, **score))
        if score["mae"] < best_score:
            best, best_score, stale = copy.deepcopy(model.state_dict()), score["mae"], 0
        else:
            stale += 1
        if epoch >= 14 and stale >= 15:
            stop = "validation_patience"
            break
    if best is None:
        raise ValueError("no complete fit epoch")
    model.load_state_dict(best)
    values = prediction(model, x["validation"], graphs["validation"], device, state)
    row = dict(family=family, size=size, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
               fit_seconds=time.monotonic() - start, completed_epochs=len(history), stop=stop, history=history,
               validation=metrics(truth, values), status="FIT_COMPLETE" if len(history) >= 5 else "INSUFFICIENT_EPOCHS")
    return row, {k: v.cpu() for k, v in best.items()}, values


def control_predict(arrays, x, name, state):
    prefix = name + "__"
    if name.startswith("ridge"):
        values = x @ arrays[prefix + "coefficient"] + arrays[prefix + "intercept"]
    else:
        values = forest_predict({k.removeprefix(prefix): arrays[k] for k in arrays if k.startswith(prefix)}, x)
    return np.asarray(values, np.float64) * state["target_scale"] + state["target_mean"]


def controls(parts, x, state, out):
    controls, arrays = {}, {}
    target = ((parts["train"].Y.to_numpy(float) - state["target_mean"]) / state["target_scale"]).astype(np.float32)
    truth = parts["validation"].Y.to_numpy(float)
    for mode in ["count", "bit"]:
        if mode == "count":
            tx, vx = x["train"], x["validation"]
        else:
            tx = normalize(features(parts["train"].canonical.tolist())[0], state)
            vx = normalize(features(parts["validation"].canonical.tolist())[0], state)
        for kind in ["ridge", "extra_trees"]:
            name, prefix = f"{kind}_{mode}", f"{kind}_{mode}__"
            model = (Ridge(alpha=10., solver="lsqr", tol=1e-7) if kind == "ridge" else
                     ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2, max_features=.5, random_state=11, n_jobs=2))
            model.fit(tx, target)
            payload = dict(coefficient=model.coef_, intercept=np.array(model.intercept_)) if kind == "ridge" else forest_arrays(model)
            arrays.update({prefix + k: v for k, v in payload.items()})
            values = control_predict(arrays, vx, name, state)
            native = model.predict(vx).astype(np.float64) * state["target_scale"] + state["target_mean"]
            if not np.allclose(values, native, atol=1e-9, rtol=0):
                raise ValueError("numeric control export parity failed")
            controls[name] = metrics(truth, values)
            np.savez(out / f"{name}_validation.npz", prediction=values, source_row=parts["validation"].source_row.to_numpy())
    np.savez_compressed(out / "controls.npz", **arrays)
    return controls


def run(config_path, out, device="cpu", screen=None):
    config = protocol(config_path)
    setup(device)
    out = cache_destination(out, "artifacts")
    data_report, parts, x, graphs, state = development(config)
    out.mkdir(parents=True)
    write_json(out / "protocol.json", config)
    write_json(out / "normalization.json", state)
    results, references = [], {}
    if screen is None:
        references = controls(parts, x, state, out)
        candidates = [(f, s, seed) for f in config["families"] for s in config["sizes"] for seed in config["seeds"]]
    else:
        root = WORKSPACE / screen
        report = read_json(root / "report.json")
        if report["schema"] != "minimol_solv_screen_v1" or read_json(root / "protocol.json") != config:
            raise ValueError("matching frozen screen required")
        if report["selected"] is None:
            raise ValueError("eligible selected architecture required")
        selected = report["selected"]
        candidates = [(selected["family"], selected["size"], 47)]
    for family, size, seed in candidates:
        row, weights, values = fit(family, size, seed, parts, x, graphs, state,
                                   config["fit_seconds"] if screen is None else config["confirmation_seconds"], device)
        name = f"{family}_{size}_{seed}"
        row["name"] = name
        torch.save(weights, out / f"{name}.pt")
        np.savez(out / f"{name}_validation.npz", prediction=values, source_row=parts["validation"].source_row.to_numpy())
        results.append(row)
        write_json(out / "progress.json", dict(results=results, controls=references, test_read=False))
        print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
        if device != "cpu":
            torch.cuda.empty_cache()
    groups = []
    if screen is None:
        for family in config["families"]:
            for size in config["sizes"]:
                rows = [r for r in results if r["family"] == family and r["size"] == size]
                if all(r["status"] == "FIT_COMPLETE" for r in rows):
                    groups.append(dict(family=family, size=size, mean_validation_mae=float(np.mean([r["validation"]["mae"] for r in rows]))))
        selected = min(groups, key=lambda g: g["mean_validation_mae"]) if groups else None
    result = dict(schema="minimol_solv_screen_v1" if screen is None else "minimol_solv_confirmation_v1",
                  results=results, controls=references, groups=groups, selected=selected, test_read=False,
                  primary_control=min(references, key=lambda n: references[n]["mae"]) if references else report["primary_control"],
                  data_counts=data_report["counts"], total_fit_seconds=sum(r["fit_seconds"] for r in results),
                  status="DEVELOPMENT_COMPLETE" if selected and all(r["status"] == "FIT_COMPLETE" for r in results) else "INCOMPLETE_SCREEN",
                  screen=None if screen is None else dict(path=screen, report_sha256=sha256_file(root / "report.json")),
                  files={p.name: sha256_file(p) for p in out.iterdir()}, automatic_publication=False)
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--screen")
    args = parser.parse_args(argv)
    with rdBase.BlockLogs():
        run(args.config, args.out, args.device, args.screen)


if __name__ == "__main__":
    main()
