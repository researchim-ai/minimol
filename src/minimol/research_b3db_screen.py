"""Bounded, validation-only B3DB multitask architecture screen. No holdout access."""

import argparse
import copy
import json
import time

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from minimol.data.featurize import collate_graphs, mol_to_graph
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.models.gnn import DirectedMPNN
from minimol.research_b3db_data import load
from minimol.research_lipo import features, setup
from minimol.tracking import sha256_file


def metrics(y, prediction):
    mask = np.isfinite(y[:, 0])
    truth, probability = y[mask, 0], prediction[mask, 0]
    reg = np.isfinite(y[:, 1])
    return dict(auroc=float(roc_auc_score(truth, probability)),
                ap=float(average_precision_score(truth, probability)),
                brier=float(brier_score_loss(truth, probability)),
                logbb_mae=float(np.abs(y[reg, 1] - prediction[reg, 1]).mean()) if reg.any() else None)


def representation(smiles, graphs=True):
    x, valid = features(smiles)
    if not valid.all():
        raise ValueError("curated representation unexpectedly invalid")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    for i, value in enumerate(smiles):
        DataStructs.ConvertToNumpyArray(generator.GetCountFingerprint(Chem.MolFromSmiles(value)), x[i, :2048])
    x[:, :2048] = np.log1p(x[:, :2048])
    return x, [mol_to_graph(s, self_loops=False) for s in smiles] if graphs else None


class Model(nn.Module):
    def __init__(self, family, size):
        super().__init__()
        self.family = family
        if family == "count_mlp":
            width, bottleneck = (128, 64) if size == "small" else (448, 128)
            self.encoder = nn.Identity()
            inputs = 2056
        elif family == "stereo_dmpnn":
            width, bottleneck = (320, 256) if size == "small" else (576, 448)
            example = mol_to_graph("CC", self_loops=False)
            self.encoder = DirectedMPNN(example.x.shape[1], example.edge_attr.shape[1], width, 3, .1)
            inputs = width + 8
        else:
            raise ValueError("unknown architecture")
        self.head = nn.Sequential(nn.Linear(inputs, bottleneck if family == "stereo_dmpnn" else width),
                                  nn.ReLU(), nn.Dropout(.1))
        hidden = bottleneck if family == "stereo_dmpnn" else width
        self.output = nn.Sequential(nn.Linear(hidden, bottleneck), nn.ReLU(), nn.Linear(bottleneck, 2))

    def forward(self, x, graph=None):
        if self.family == "stereo_dmpnn":
            x = torch.cat([self.encoder(**graph), x[:, 2048:]], dim=1)
        return self.output(self.head(x))


def batch(model, x, graphs, ids, device):
    graph = None
    if model.family == "stereo_dmpnn":
        graph = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in collate_graphs([graphs[int(i)] for i in ids]).items()}
    return model(torch.from_numpy(x[ids]).to(device), graph)


def loss(prediction, y):
    classification = torch.isfinite(y[:, 0])
    regression = torch.isfinite(y[:, 1])
    result = prediction.sum() * 0
    if classification.any():
        result = result + nn.functional.binary_cross_entropy_with_logits(
            prediction[classification, 0], y[classification, 0])
    if regression.any():
        result = result + .2 * nn.functional.mse_loss(prediction[regression, 1], y[regression, 1])
    return result


def predict(model, x, graphs, device, mean, scale):
    model.eval()
    with torch.no_grad():
        raw = torch.cat([batch(model, x, graphs, ids, device).cpu() for ids in
                         np.array_split(np.arange(len(x)), max(1, (len(x) + 63) // 64))]).numpy()
    raw[:, 0] = 1 / (1 + np.exp(-np.clip(raw[:, 0], -60, 60)))
    raw[:, 1] = raw[:, 1] * scale + mean
    return raw


def run(config_path, out, device="cpu"):
    config = read_json(config_path)
    if config.get("schema") != "minimol_b3db_screen_config_v1":
        raise ValueError("screen protocol required")
    for name, digest in config["code_pins"].items():
        if sha256_file(WORKSPACE / name) != digest:
            raise ValueError(f"frozen code changed: {name}")
    data = WORKSPACE / config["data"]
    if sha256_file(data / "report.json") != config["data_report_sha256"]:
        raise ValueError("data protocol changed")
    if config["seeds"] != [11, 29] or config["families"] != ["count_mlp", "stereo_dmpnn"]:
        raise ValueError("fixed screen candidates required")
    if config["sizes"] != ["small", "large"] or not 1 <= config["fit_seconds"] <= 180:
        raise ValueError("bounded screen required")
    if config["epochs"] != 120 or config["batch_size"] != 64:
        raise ValueError("fixed epoch/batch protocol required")
    setup(device)
    out = cache_destination(out, "artifacts")
    write_json(out / "protocol.json", config | dict(config_sha256=sha256_file(config_path), device=device))
    _, parts = load(config["data"], ("train", "validation"))
    arrays, graphs = {}, {}
    for role, part in parts.items():
        arrays[role], graphs[role] = representation(part["smiles"])
    mean = arrays["train"][:, 2048:].mean(0)
    scale = np.maximum(arrays["train"][:, 2048:].std(0), 1e-6)
    for x in arrays.values():
        x[:, 2048:] = np.clip((x[:, 2048:] - mean) / scale, -10, 10)
    y = parts["train"]["y"].astype(np.float32)
    reg_mean, reg_scale = float(np.nanmean(y[:, 1])), max(float(np.nanstd(y[:, 1])), 1e-6)
    target = y.copy()
    target[:, 1] = (target[:, 1] - reg_mean) / reg_scale
    np.savez(out / "train_normalization.npz", descriptor_mean=mean, descriptor_scale=scale,
             regression_mean=reg_mean, regression_scale=reg_scale)
    results, controls = [], {}
    labelled = np.isfinite(y[:, 0])
    for name, control in [
        ("logistic", LogisticRegression(C=1, max_iter=2000, random_state=11)),
        ("extra_trees", ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2,
                                             max_features=.5, n_jobs=2, random_state=11))]:
        control.fit(arrays["train"][labelled], y[labelled, 0])
        prediction = np.column_stack([control.predict_proba(arrays["validation"])[:, 1],
                                      np.full(len(arrays["validation"]), reg_mean)])
        controls[name] = metrics(parts["validation"]["y"], prediction)
        np.savez(out / f"control_{name}_validation.npz", prediction=prediction,
                 entity_id=parts["validation"]["entity_id"])
    total_fit_seconds = 0.
    for family in config["families"]:
        for size in config["sizes"]:
            for seed in config["seeds"]:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = Model(family, size).to(device)
                count = sum(p.numel() for p in model.parameters())
                if count > 1_500_000:
                    raise ValueError("parameter cap exceeded")
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
                best, best_score, stale, history = None, -1., 0, []
                start = time.monotonic()
                rng = np.random.default_rng(seed)
                stopped = "epoch_cap"
                for epoch in range(config["epochs"]):
                    model.train()
                    order = rng.permutation(len(y))
                    complete = True
                    for offset in range(0, len(order), config["batch_size"]):
                        if time.monotonic() - start >= config["fit_seconds"]:
                            complete = False
                            break
                        ids = order[offset:offset + config["batch_size"]]
                        optimizer.zero_grad(set_to_none=True)
                        value = loss(batch(model, arrays["train"], graphs["train"], ids, device),
                                     torch.from_numpy(target[ids]).to(device))
                        if not torch.isfinite(value):
                            raise ValueError("nonfinite training loss")
                        value.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.)
                        optimizer.step()
                    if not complete:
                        stopped = "fit_time_cap"
                        break
                    prediction = predict(model, arrays["validation"], graphs["validation"], device, reg_mean, reg_scale)
                    score = metrics(parts["validation"]["y"], prediction)
                    history.append(dict(epoch=epoch + 1, **score))
                    if score["auroc"] > best_score:
                        best_score, best, stale = score["auroc"], copy.deepcopy(model.state_dict()), 0
                    else:
                        stale += 1
                    if epoch >= 14 and stale >= 10:
                        stopped = "validation_patience"
                        break
                elapsed = time.monotonic() - start
                total_fit_seconds += elapsed
                name = f"{family}_{size}_{seed}"
                row = dict(name=name, family=family, size=size, seed=seed, parameters=count,
                           fit_seconds=elapsed, completed_epochs=len(history), stop=stopped, history=history,
                           status="SCREEN_COMPLETE" if len(history) >= 5 else "INSUFFICIENT_EPOCHS")
                if best is not None:
                    model.load_state_dict(best)
                    prediction = predict(model, arrays["validation"], graphs["validation"], device, reg_mean, reg_scale)
                    row["validation"] = metrics(parts["validation"]["y"], prediction)
                    torch.save({k: v.cpu() for k, v in best.items()}, out / f"{name}.pt")
                    np.savez(out / f"{name}_validation.npz", prediction=prediction,
                             entity_id=parts["validation"]["entity_id"])
                results.append(row)
                write_json(out / "progress.json", dict(results=results, controls=controls, holdout_scored=False))
                print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
                del optimizer, model, best
                if device != "cpu":
                    torch.cuda.empty_cache()
    groups = []
    for family in config["families"]:
        for size in config["sizes"]:
            rows = [r for r in results if r["family"] == family and r["size"] == size]
            if all(r["status"] == "SCREEN_COMPLETE" for r in rows):
                groups.append(dict(family=family, size=size,
                                   mean_validation_auroc=float(np.mean([r["validation"]["auroc"] for r in rows]))))
    selected = max(groups, key=lambda g: g["mean_validation_auroc"]) if groups else None
    report = dict(schema="minimol_b3db_screen_v1", results=results, controls=controls, groups=groups,
                  selected=selected, total_fit_seconds=total_fit_seconds, holdout_scored=False,
                  external_scored=False, source_study_disjoint=False, superiority_claim=False,
                  status="VALIDATION_SCREEN_ONLY" if selected else "NO_ELIGIBLE_SCREEN_CANDIDATE",
                  files={p.name: sha256_file(p) for p in out.iterdir()}, automatic_publication=False)
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    args = parser.parse_args(argv)
    with rdBase.BlockLogs():
        run(args.config, args.out, args.device)


if __name__ == "__main__":
    main()
