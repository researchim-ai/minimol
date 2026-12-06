"""Bounded BBB classification with validation AUROC selection and portable weights."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from torch import nn

from minimol.hub.core import WORKSPACE, cache_destination, environment, read_json, write_json
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]


def features(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                          includeChirality=True)
    output = np.zeros((len(smiles), 2048), np.float32)
    valid = np.zeros(len(smiles), bool)
    for i, value in enumerate(smiles):
        if not isinstance(value, str) or not 1 <= len(value) <= 8192:
            continue
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(value)
        if molecule is None or molecule.GetNumAtoms() == 0:
            continue
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), output[i])
        valid[i] = True
    return output, valid


class BBB(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2048, 32), nn.SiLU(), nn.Dropout(.2),
                                 nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def metrics(y, probability):
    y = np.asarray(y, np.float64)
    probability = np.asarray(probability, np.float64)
    if y.ndim != 1 or probability.shape != y.shape or not len(y) or not np.isfinite(probability).all():
        raise ValueError("aligned finite nonempty predictions required")
    if set(np.unique(y)) != {0, 1} or np.any((probability < 0) | (probability > 1)):
        raise ValueError("both binary classes and bounded probabilities required")
    return dict(auroc=float(roc_auc_score(y, probability)),
                average_precision=float(average_precision_score(y, probability)),
                brier=float(np.square(y - probability).mean()),
                log_loss=float(log_loss(y, np.clip(probability, 1e-12, 1 - 1e-12), labels=[0, 1])),
                accuracy_at_0_5=float(np.mean((probability >= .5) == y)))


def artifact(path):
    path = (WORKSPACE / path).resolve()
    if not path.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("artifact cache required")
    return path


def protocol(path):
    config = read_json(path)
    if config.get("schema") != "minimol_bbb_protocol_v1" or config["seeds"] != SEEDS:
        raise ValueError("frozen BBB protocol required")
    if config["code_sha256"] != sha256_file(__file__):
        raise ValueError("training/runtime code changed")
    root = artifact(config["data"])
    if sha256_file(root / "report.json") != config["data_report_sha256"]:
        raise ValueError("data report changed")
    report = read_json(root / "report.json")
    if report["endpoint"] != "bbb_martins" or report["primary_metric"] != "roc-auc":
        raise ValueError("BBB AUROC source required")
    if config["selection"] != "validation_auroc_earliest_tie" or config["ensemble"] != "equal_probability_mean":
        raise ValueError("predeclared selection/ensemble required")
    return config, root, report


def development(path):
    config, root, report = protocol(path)
    parts = []
    # Deliberately never invoke a whole-dataset verifier: it would open test_reference.csv.
    for split in ("train", "validation"):
        file = root / f"{split}.csv"
        if sha256_file(file) != report["files"][file.name]:
            raise ValueError("development input changed")
        frame = pd.read_csv(file)
        x, valid = features(frame.Drug.tolist())
        y = frame.Y.to_numpy(np.float32)
        if not valid.all() or set(np.unique(y)) != {0., 1.}:
            raise ValueError("valid development structures and both binary classes required")
        parts.append((x, y, frame))
    if set(parts[0][2].canonical) & set(parts[1][2].canonical):
        raise ValueError("development identity overlap")
    if set(parts[0][2].group) & set(parts[1][2].group):
        raise ValueError("development scaffold-group overlap")
    return config, parts


def setup(device):
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("CPU or GPU0 only")
    torch.set_num_threads(2)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "cuda:0":
        if not torch.cuda.is_available():
            raise ValueError("GPU0 unavailable; no silent device switch")
        torch.cuda.set_per_process_memory_fraction(.08, 0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def train(path, seed, out, device="cpu"):
    config, parts = development(path)
    if seed not in SEEDS:
        raise ValueError("predeclared seed required")
    out = cache_destination(out, "artifacts")
    setup(device)
    torch.manual_seed(seed)
    model = BBB().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    (x, y, frame), (vx, vy, vframe) = parts
    tx, ty, tvx = [torch.as_tensor(a, device=device) for a in (x, y, vx)]
    generator = torch.Generator().manual_seed(seed)
    best_auc, best_epoch, best_state = -1., 0, None
    history = []
    started = time.monotonic()
    timed_out = False
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator).to(device)
        for indices in order.split(config["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(tx[indices]), ty[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            probability = model(tvx).sigmoid().cpu().numpy()
        score = metrics(vy, probability)
        history.append(dict(epoch=epoch, **score))
        if score["auroc"] > best_auc:
            best_auc, best_epoch = score["auroc"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if time.monotonic() - started > config["max_seconds_per_fit"]:
            timed_out = True
            break
        if epoch >= config["min_epochs"] and epoch - best_epoch >= config["patience"]:
            break
    if timed_out:
        raise ValueError("fit exceeded frozen time budget; not an accepted completed fit")
    model.cpu().load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(vx)).sigmoid().numpy()
    out.mkdir(parents=True)
    torch.save(best_state, out / "weights.pt")
    np.save(out / "validation_probability.npy", prediction, allow_pickle=False)
    write_json(out / "history.json", history)
    report = dict(schema="minimol_bbb_model_v1", seed=seed, endpoint="bbb_martins",
                  parameters=sum(p.numel() for p in model.parameters()), device=device,
                  best_epoch=best_epoch, completed_epochs=epoch,
                  fit_seconds=time.monotonic() - started, selection=config["selection"],
                  train_rows=len(x), validation_rows=len(vx),
                  train_source_rows=frame.source_row.tolist(),
                  validation_source_rows=vframe.source_row.tolist(),
                  train_prior=float(y.mean()), validation=metrics(vy, prediction),
                  protocol=config, code_sha256=sha256_file(__file__), runtime=environment(),
                  files={n: sha256_file(out / n) for n in
                         ["weights.pt", "history.json", "validation_probability.npy"]},
                  test_read=False, rights="LOCAL_USE; not a public release or clinical predictor")
    write_json(out / "report.json", report)
    return report


def controls(path, out):
    config, parts = development(path)
    out = cache_destination(out, "artifacts")
    (x, y, _), (vx, vy, _) = parts
    # Convex fit: one fixed logistic control, no seed sweep or validation C search.
    model = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-6)
    model.fit(x, y)
    if model.n_iter_[0] >= 1000:
        raise ValueError("logistic control did not converge")
    out.mkdir(parents=True)
    np.savez(out / "controls.npz", coefficient=model.coef_.astype(np.float64),
             intercept=model.intercept_, train_x=x, train_y=y)
    scores = control_predict(out / "controls.npz", vx, float(y.mean()))
    np.savez(out / "validation_probability.npz", **scores)
    report = dict(schema="minimol_bbb_controls_v1", protocol=config,
                  code_sha256=sha256_file(__file__), train_prior=float(y.mean()),
                  logistic_coefficients=2049, knn_reference_rows=len(x),
                  knn="five nearest Tanimoto neighbours, stable TRAIN row tie order; unweighted mean",
                  validation={name: metrics(vy, p) for name, p in scores.items()}, test_read=False,
                  files={n: sha256_file(out / n) for n in ["controls.npz", "validation_probability.npz"]})
    write_json(out / "report.json", report)
    return report


def control_predict(file, x, prior):
    from scipy.special import expit

    with np.load(file, allow_pickle=False) as data:
        linear = expit((x @ data["coefficient"].T + data["intercept"]).ravel())
        reference, labels = data["train_x"], data["train_y"]
    # Bound query batching; no dependence on test order or labels.
    values = []
    for batch in np.array_split(x, max(1, (len(x) + 127) // 128)):
        intersection = batch @ reference.T
        union = batch.sum(1)[:, None] + reference.sum(1)[None, :] - intersection
        similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        indices = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
        values.extend(labels[indices].mean(1).tolist())
    return dict(logistic=linear, tanimoto5=np.array(values), prior=np.full(len(x), prior))


def load(run):
    root = artifact(run)
    report = read_json(root / "report.json")
    if report.get("schema") not in {"minimol_bbb_model_v1", "minimol_bbb_controls_v1"}:
        raise ValueError("BBB model or controls required")
    if report["code_sha256"] != sha256_file(__file__):
        raise ValueError("frozen runtime changed")
    for name, pin in report["files"].items():
        if Path(name).name != name or sha256_file(root / name) != pin:
            raise ValueError("model artifact changed")
    if report["schema"] == "minimol_bbb_controls_v1":
        return root, report, None
    model = BBB().eval()
    model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
    return root, report, model


def predict(run, records):
    root = artifact(run)
    report = read_json(root / "report.json")
    if not records or len(records) > 4096 or any(set(row) != {"smiles"} for row in records):
        raise ValueError("1..4096 records with only smiles required")
    x, valid = features([row["smiles"] for row in records])
    if report.get("schema") == "minimol_bbb_ensemble_v1":
        if report["code_sha256"] != sha256_file(__file__):
            raise ValueError("frozen ensemble runtime changed")
        members = []
        for member in report["members"]:
            if sha256_file(artifact(member["run"]) / "report.json") != member["report_sha256"]:
                raise ValueError("ensemble member changed")
            members.append(np.array([row["probability"] for row in predict(member["run"], records)]))
        probability = np.mean(members, axis=0)
    else:
        _, report, model = load(run)
        if model is None:
            raise ValueError("controls are not a neural serving model")
        with torch.no_grad():
            probability = model(torch.from_numpy(x)).sigmoid().numpy().astype(np.float64)
        probability[~valid] = report["train_prior"]
    return [dict(probability=float(p), valid_structure=bool(v),
                 fallback=None if v else "fixed_train_prior", endpoint="bbb_martins")
            for p, v in zip(probability, valid, strict=True)]


def ensemble(config_path, out):
    config = read_json(config_path)
    if set(config) != {"schema", "members"} or config["schema"] != "minimol_bbb_ensemble_config_v1":
        raise ValueError("fixed BBB ensemble config required")
    reports = []
    for member in config["members"]:
        if sha256_file(artifact(member["run"]) / "report.json") != member["report_sha256"]:
            raise ValueError("member pin changed")
        _, report, _ = load(member["run"])
        if report["schema"] != "minimol_bbb_model_v1":
            raise ValueError("neural members required")
        reports.append(report)
    if [r["seed"] for r in reports] != SEEDS or any(r["protocol"] != reports[0]["protocol"] for r in reports):
        raise ValueError("all fixed seeds and common protocol required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = dict(schema="minimol_bbb_ensemble_v1", members=config["members"],
                  parameters=sum(r["parameters"] for r in reports),
                  aggregation="equal_probability_mean", protocol=reports[0]["protocol"],
                  train_prior=reports[0]["train_prior"], code_sha256=sha256_file(__file__))
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("protocol")
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--out", required=True)
    for name in ("controls", "ensemble"):
        sub = commands.add_parser(name)
        sub.add_argument("config")
        sub.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        result = train(args.protocol, args.seed, args.out, args.device)
    elif args.command == "controls":
        result = controls(args.config, args.out)
    else:
        result = ensemble(args.config, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
