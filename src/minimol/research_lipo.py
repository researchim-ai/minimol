"""Frozen compact residual lipophilicity regression and numeric-only controls."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from torch import nn

from minimol.hub.core import WORKSPACE, cache_destination, environment, read_json, write_json
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]
DESCRIPTORS = ["MolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotatableBonds", "RingCount", "FractionCSP3"]


def features(smiles):
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    x = np.zeros((len(smiles), 2056), np.float32)
    valid = np.zeros(len(smiles), bool)
    for i, value in enumerate(smiles):
        if not isinstance(value, str) or not 1 <= len(value) <= 8192:
            continue
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(value)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        DataStructs.ConvertToNumpyArray(fp.GetFingerprint(mol), x[i, :2048])
        x[i, 2048:] = [Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
                       Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
                       Lipinski.NumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol),
                       rdMolDescriptors.CalcFractionCSP3(mol)]
        valid[i] = np.isfinite(x[i]).all()
    return x, valid


def normalize(x, state):
    result = x.copy()
    result[:, 2048:] = (result[:, 2048:] - np.array(state["descriptor_mean"])) / np.array(state["descriptor_scale"])
    return result


def state_from_train(x, y):
    residual = y - x[:, 2049]
    return dict(descriptor_mean=x[:, 2048:].mean(0).tolist(),
                descriptor_scale=np.maximum(x[:, 2048:].std(0), 1e-6).tolist(),
                residual_mean=float(residual.mean()), residual_scale=max(float(residual.std()), 1e-6),
                train_median=float(np.median(y)))


class Lipo(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2056, 32), nn.SiLU(), nn.Dropout(.1),
                                 nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def metrics(y, prediction):
    y, prediction = np.asarray(y, np.float64), np.asarray(prediction, np.float64)
    if y.ndim != 1 or len(y) < 2 or y.shape != prediction.shape or not np.isfinite([y, prediction]).all():
        raise ValueError("aligned nonempty finite regression outcomes required")
    correlation = float(spearmanr(y, prediction).statistic) if np.std(prediction) > 0 and np.std(y) > 0 else None
    return dict(mae=float(np.abs(y - prediction).mean()),
                rmse=float(np.sqrt(np.square(y - prediction).mean())), spearman=correlation)


def artifact(path):
    path = (WORKSPACE / path).resolve()
    if not path.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("artifact cache required")
    return path


def protocol(path):
    config = read_json(path)
    if config.get("schema") != "minimol_lipo_protocol_v1" or config["seeds"] != SEEDS:
        raise ValueError("frozen lipophilicity protocol required")
    if config["code_sha256"] != sha256_file(__file__):
        raise ValueError("frozen training code changed")
    if config["selection"] != "validation_mae_earliest_tie":
        raise ValueError("MAE selection required")
    root = artifact(config["data"])
    if sha256_file(root / "report.json") != config["data_report_sha256"]:
        raise ValueError("data report changed")
    report = read_json(root / "report.json")
    if report["endpoint"] != "lipophilicity_astrazeneca" or report["primary_metric"] != "mae":
        raise ValueError("lipophilicity MAE source required")
    return config, root, report


def development(path):
    config, root, report = protocol(path)
    parts = []
    for split in ("train", "validation"):
        file = root / f"{split}.csv"
        if sha256_file(file) != report["files"][file.name]:
            raise ValueError("development input changed")
        frame = pd.read_csv(file)
        x, valid = features(frame.Drug.tolist())
        y = frame.Y.to_numpy(np.float32)
        if not valid.all() or not np.isfinite(y).all():
            raise ValueError("valid finite development data required")
        parts.append((x, y, frame))
    for column in ("canonical", "group"):
        if set(parts[0][2][column]) & set(parts[1][2][column]):
            raise ValueError("development identity/group overlap")
    return config, parts


def setup(device):
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 only")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("GPU0 unavailable")
        torch.cuda.set_per_process_memory_fraction(.08, 0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def decode(raw_x, residual, state):
    return raw_x[:, 2049].astype(np.float64) + state["residual_mean"] + np.asarray(residual, np.float64) * state["residual_scale"]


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
    target = (y - x[:, 2049] - state["residual_mean"]) / state["residual_scale"]
    tx, ty, tvx = [torch.as_tensor(a, device=device) for a in (nx, target, nvx)]
    model = Lipo().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, weights = float("inf"), 0, None
    history = []
    started = time.monotonic()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).to(device).split(config["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(model(tx[indices]), ty[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = decode(vx, model(tvx).cpu().numpy(), state)
        score = metrics(vy, prediction)
        history.append(dict(epoch=epoch, **score))
        if score["mae"] < best:
            best, best_epoch = score["mae"], epoch
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if time.monotonic() - started > config["max_seconds_per_fit"]:
            raise ValueError("fit exceeded frozen budget")
        if epoch >= config["min_epochs"] and epoch - best_epoch >= config["patience"]:
            break
    out.mkdir(parents=True)
    torch.save(weights, out / "weights.pt")
    model.cpu().load_state_dict(weights)
    with torch.no_grad():
        prediction = decode(vx, model(torch.from_numpy(nvx)).numpy(), state)
    np.save(out / "validation_prediction.npy", prediction, allow_pickle=False)
    write_json(out / "history.json", history)
    report = dict(schema="minimol_lipo_model_v1", seed=seed, protocol=config, state=state,
                  parameters=sum(p.numel() for p in model.parameters()), device=device,
                  best_epoch=best_epoch, completed_epochs=epoch, fit_seconds=time.monotonic() - started,
                  validation=metrics(vy, prediction), test_read=False,
                  files={n: sha256_file(out / n) for n in ["weights.pt", "history.json", "validation_prediction.npy"]},
                  code_sha256=sha256_file(__file__), runtime=environment(), rights="LOCAL_USE")
    write_json(out / "report.json", report)
    return report


def forest_arrays(forest):
    result = {key: [] for key in ["left", "right", "feature", "threshold", "value"]}
    roots, offset = [], 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        roots.append(offset)
        for key, values in [("left", tree.children_left), ("right", tree.children_right)]:
            result[key].append(np.where(values < 0, -1, values + offset).astype(np.int32))
        result["feature"].append(tree.feature.astype(np.int32))
        result["threshold"].append(tree.threshold)
        result["value"].append(tree.value[:, 0, 0])
        offset += tree.node_count
    return {"forest_" + key: np.concatenate(values) for key, values in result.items()} | {"forest_roots": np.array(roots, np.int32)}


def forest_predict(arrays, x):
    result = np.zeros(len(x), np.float64)
    for root in arrays["forest_roots"]:
        index = np.full(len(x), root, np.int32)
        while True:
            active = np.flatnonzero(arrays["forest_left"][index] >= 0)
            if not len(active):
                break
            nodes = index[active]
            left = x[active, arrays["forest_feature"][nodes]] <= arrays["forest_threshold"][nodes]
            index[active] = np.where(left, arrays["forest_left"][nodes], arrays["forest_right"][nodes])
        result += arrays["forest_value"][index]
    return result / len(arrays["forest_roots"])


def controls(path, out):
    config, parts = development(path)
    out = cache_destination(out, "artifacts")
    (x, y, _), (vx, vy, _) = parts
    state = state_from_train(x, y)
    nx = normalize(x, state)
    target = (y - x[:, 2049] - state["residual_mean"]) / state["residual_scale"]
    ridge = Ridge(alpha=10., solver="lsqr", tol=1e-7).fit(nx, target)
    forest = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2, max_features=.5,
                                 random_state=11, n_jobs=2).fit(nx, target)
    arrays = forest_arrays(forest)
    error = float(np.max(np.abs(forest.predict(normalize(vx, state)) - forest_predict(arrays, normalize(vx, state)))))
    if error > 1e-10:
        raise ValueError("numeric tree export parity failed")
    out.mkdir(parents=True)
    np.savez(out / "controls.npz", coefficient=ridge.coef_, intercept=np.array([ridge.intercept_]),
             train_fp=x[:, :2048], train_y=y, **arrays)
    scores = control_predict(out / "controls.npz", vx, state)
    np.savez(out / "validation_prediction.npz", **scores)
    report = dict(schema="minimol_lipo_controls_v1", protocol=config, state=state,
                  ridge_coefficients=2057, extra_trees=128, forest_nodes=len(arrays["forest_left"]),
                  exported_forest_max_error=error, test_read=False,
                  validation={name: metrics(vy, p) for name, p in scores.items()},
                  files={n: sha256_file(out / n) for n in ["controls.npz", "validation_prediction.npz"]},
                  code_sha256=sha256_file(__file__), rights="LOCAL_USE")
    write_json(out / "report.json", report)
    return report


def control_predict(file, x, state):
    nx = normalize(x, state)
    with np.load(file, allow_pickle=False) as arrays:
        ridge = decode(x, nx @ arrays["coefficient"] + arrays["intercept"][0], state)
        forest = decode(x, forest_predict(arrays, nx), state)
        fp, labels = arrays["train_fp"], arrays["train_y"]
    nearest = []
    for batch in np.array_split(x[:, :2048], max(1, (len(x) + 127) // 128)):
        intersection = batch @ fp.T
        union = batch.sum(1)[:, None] + fp.sum(1)[None, :] - intersection
        similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        selected = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
        nearest.extend(labels[selected].mean(1).tolist())
    return dict(ridge=ridge, extra_trees=forest, tanimoto5=np.array(nearest),
                clogp=x[:, 2049].astype(np.float64), median=np.full(len(x), state["train_median"]))


def load(run):
    root = artifact(run)
    report = read_json(root / "report.json")
    if report.get("schema") not in {"minimol_lipo_model_v1", "minimol_lipo_controls_v1"}:
        raise ValueError("lipophilicity model or controls required")
    if report["code_sha256"] != sha256_file(__file__):
        raise ValueError("frozen runtime changed")
    for name, pin in report["files"].items():
        if Path(name).name != name or sha256_file(root / name) != pin:
            raise ValueError("model artifact changed")
    model = None
    if report["schema"] == "minimol_lipo_model_v1":
        model = Lipo().eval()
        model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
    return root, report, model


def predict(run, records):
    _, report, model = load(run)
    if model is None or not records or len(records) > 4096 or any(set(row) != {"smiles"} for row in records):
        raise ValueError("neural model and 1..4096 records with only smiles required")
    x, valid = features([row["smiles"] for row in records])
    with torch.no_grad():
        prediction = decode(x, model(torch.from_numpy(normalize(x, report["state"]))).numpy(), report["state"])
    prediction[~valid] = report["state"]["train_median"]
    return [dict(value=float(v), valid_structure=bool(ok), fallback=None if ok else "fixed_train_median",
                 endpoint="lipophilicity_astrazeneca") for v, ok in zip(prediction, valid, strict=True)]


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
