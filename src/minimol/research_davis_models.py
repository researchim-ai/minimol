"""Compact censored binding fusion and antisymmetric matched-mutant potentials."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from torch import nn

from minimol import research_davis_data as data
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_gb1 import setup
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]
PROTEIN_WIDTH = 2468


def molecule_features(smiles):
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    values = []
    for value in smiles:
        mol = Chem.MolFromSmiles(value)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("single valid molecular structure required")
        x = np.zeros(1024, np.float32)
        DataStructs.ConvertToNumpyArray(fp.GetFingerprint(mol), x)
        values.append(x)
    return np.array(values, np.float32)


def protein_features(sequences):
    rows = []
    for s in sequences:
        if not isinstance(s, str) or not 31 <= len(s) <= 6000 or set(s) - set(data.AA):
            raise ValueError("complete canonical protein context31..6000AA required,no truncation")
        c = np.array([data.AA.index(a) for a in s], np.int64)
        one = np.bincount(c, minlength=20) / len(c)
        two = np.bincount(c[:-1] * 20 + c[1:], minlength=400) / (len(c) - 1)
        three = np.bincount((c[:-2] * 400 + c[1:-1] * 20 + c[2:]) % 2048, minlength=2048) / (
            len(c) - 2
        )
        rows.append(np.concatenate([one, two, three]))
    return np.array(rows, np.float32)


def local_features(sequences, positions):
    result = np.zeros((len(sequences), 31, 21), np.float32)
    for i, (sequence, pos) in enumerate(zip(sequences, positions, strict=True)):
        if not 0 <= int(pos) < len(sequence):
            raise ValueError("valid single-mutation position required")
        for j, k in enumerate(range(int(pos) - 15, int(pos) + 16)):
            index = data.AA.index(sequence[k]) if 0 <= k < len(sequence) else 20
            result[i, j, index] = 1
    return result.reshape(len(sequences), 651)


class Bind(nn.Module):
    def __init__(self, kind="fusion"):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.out = nn.Linear(1024 + PROTEIN_WIDTH, 1)
            return
        self.mol = nn.Sequential(
            nn.Linear(1024, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.1)
        )
        if kind == "fusion":
            self.protein = nn.Sequential(
                nn.Linear(PROTEIN_WIDTH, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.1)
            )
            width = 512
        elif kind == "ligand_only":
            width = 128
        else:
            raise ValueError("fixed fusion/ligand_only/linear architecture required")
        self.out = nn.Sequential(
            nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, d, p):
        if self.kind == "linear":
            return self.out(torch.cat([d, p], 1)).squeeze(1)
        d = self.mol(d)
        if self.kind == "fusion":
            p = self.protein(p)
            d = torch.cat([d, p, d * p, (d - p).abs()], 1)
        return self.out(d).squeeze(1)


class Precision(nn.Module):
    def __init__(self):
        super().__init__()
        self.mol = nn.Sequential(
            nn.Linear(1024, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32)
        )
        self.protein = nn.Sequential(
            nn.Linear(PROTEIN_WIDTH + 651, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32)
        )
        self.head = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, d, wt, mut):
        d = self.mol(d)
        return (self.head(d * self.protein(mut)) - self.head(d * self.protein(wt))).squeeze(1)


def network(task, kind):
    if task == "bind":
        return Bind(kind)
    if task == "precision" and kind == "potential":
        return Precision()
    raise ValueError("fixed task-specific architecture required")


def dependencies():
    return dict(
        data=sha256_file(data.__file__),
        setup=sha256_file(Path(__file__).with_name("research_gb1.py")),
    )


def protocol(path):
    p = read_json(path)
    expected = dict(
        schema="minimol_davis_protocol_v1",
        seeds=SEEDS,
        epochs=120,
        batch=2048,
        lr=0.001,
        weight_decay=0.001,
        patience=20,
        min_epochs=30,
        bound_weight=0.25,
        precision_shrink=0.01,
        selection="exact_MAE_plus_quarter_mean_bound_violation",
        protein_scale_floor=0.01,
        assessment_gate="mean_neural_validation_risk_below_constant_or_zero",
        ensemble_weights=[1 / 3] * 3,
    )
    if set(p) != set(expected) | {"data", "data_report_sha256", "task"} or any(
        p.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("fixed Davis pilot recipe required")
    root, r, entities = data.load(p["data"])
    if p["task"] != r["task"] or sha256_file(root / "report.json") != p["data_report_sha256"]:
        raise ValueError("task data identity changed")
    return p, root, r, entities


def residual(pred, value, relations):
    return np.where(
        relations == "=",
        pred - value,
        np.where(relations == "<=", np.maximum(pred - value, 0), np.maximum(value - pred, 0)),
    )


def metrics(value, relations, pred):
    value, pred = np.asarray(value, float), np.asarray(pred, float)
    relations = np.asarray(relations)
    if (
        len(pred) != len(value)
        or not len(value)
        or not np.isfinite(value).all()
        or not np.isfinite(pred).all()
        or not set(relations) <= {"=", "<=", ">="}
    ):
        raise ValueError("finite aligned interval labels/predictions required")
    exact = relations == "="
    bounded = ~exact
    err = residual(pred, value, relations)
    mae = float(abs(err[exact]).mean()) if exact.any() else None
    violation = float(err[bounded].mean()) if bounded.any() else 0.0
    rho = (
        float(spearmanr(value[exact], pred[exact]).statistic)
        if exact.sum() > 1 and np.unique(value[exact]).size > 1 and np.unique(pred[exact]).size > 1
        else None
    )
    return dict(
        rows=len(value),
        exact=int(exact.sum()),
        bounds=int(bounded.sum()),
        mae_exact=mae,
        rmse_exact=float(np.sqrt(np.mean(err[exact] ** 2))) if exact.any() else None,
        spearman_exact=rho,
        mean_bound_violation=violation,
        bound_violation_rate=float((err[bounded] > 0).mean()) if bounded.any() else None,
        interval_rmse=float(np.sqrt(np.mean(err**2))),
        selection_risk=mae + 0.25 * violation if mae is not None else None,
    )


def normalization(t, entities, task):
    exact = t.relation.eq("=")
    y = t.loc[exact, "value"].to_numpy(float)
    if len(y) < 5:
        raise ValueError("at least5TRAIN exact observations required")
    ids = np.unique(t.target_index if task == "bind" else np.concatenate([t.wt_index, t.mut_index]))
    pf = protein_features([entities["proteins"][int(i)]["sequence"] for i in ids])
    return dict(
        target_mean=float(y.mean()) if task == "bind" else 0.0,
        target_scale=max(float(y.std()) if task == "bind" else float(np.sqrt(np.mean(y * y))), 0.1),
        protein_mean=pf.mean(0).tolist(),
        protein_scale=np.maximum(pf.std(0), 0.01).tolist(),
        fit_split="train",
        exact_labels_only_for_target_scaler=True,
    )


def inputs(frame, entities, stats, task):
    mol = molecule_features([d["smiles"] for d in entities["drugs"]])[
        frame.drug_index.to_numpy(int)
    ]
    sequences = [p["sequence"] for p in entities["proteins"]]
    pf = (protein_features(sequences) - np.array(stats["protein_mean"], np.float32)) / np.array(
        stats["protein_scale"], np.float32
    )
    if task == "bind":
        return [mol, pf[frame.target_index.to_numpy(int)]]
    wt = frame.wt_index.to_numpy(int)
    mut = frame.mut_index.to_numpy(int)
    pos = frame.position.to_numpy(int)
    local_wt = local_features([sequences[i] for i in wt], pos)
    local_mut = local_features([sequences[i] for i in mut], pos)
    return [mol, np.concatenate([pf[wt], local_wt], 1), np.concatenate([pf[mut], local_mut], 1)]


def infer(model, arrays, stats, device="cpu"):
    model.eval()
    values = []
    with torch.inference_mode():
        for i in range(0, len(arrays[0]), 2048):
            x = [
                torch.as_tensor(a[i : i + 2048], dtype=torch.float32, device=device) for a in arrays
            ]
            values.append(model(*x).cpu().numpy())
    return np.concatenate(values).astype(float) * stats["target_scale"] + stats["target_mean"]


def train(protocol_path, out, *, seed=11, device="cpu", seconds=120, kind=None):
    if seed not in SEEDS or not 1 <= seconds <= 120:
        raise ValueError("fixed seed and bounded budget required")
    setup(device)
    p, root, dr, entities = protocol(protocol_path)
    task = p["task"]
    kind = kind or ("fusion" if task == "bind" else "potential")
    if task == "precision" and kind != "potential":
        raise ValueError("antisymmetric potential required")
    t, v = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    stats = normalization(t, entities, task)
    tx = inputs(t, entities, stats, task)
    vx = inputs(v, entities, stats, task)
    tx = [torch.tensor(a, dtype=torch.float32, device=device) for a in tx]
    y = torch.tensor(
        (t.value.to_numpy(float) - stats["target_mean"]) / stats["target_scale"],
        dtype=torch.float32,
        device=device,
    )
    eq = torch.tensor(t.relation.eq("=").to_numpy(), device=device)
    upper = torch.tensor(t.relation.eq("<=").to_numpy(), device=device)
    torch.manual_seed(seed)
    model = network(task, kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best = None
    best_key = None
    best_epoch = 0
    history = []
    partial = 0
    started = time.monotonic()
    for epoch in range(1, p["epochs"] + 1):
        model.train()
        losses = []
        complete = True
        for batch in torch.randperm(len(t), generator=generator).split(p["batch"]):
            if time.monotonic() - started >= seconds:
                complete = False
                partial = len(losses)
                break
            ix = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(*[a[ix] for a in tx])
            error = pred - y[ix]
            interval = torch.where(upper[ix], torch.relu(error), torch.relu(-error))
            e = eq[ix]
            loss = (error.square() * e).sum() / e.sum().clamp_min(1) + p["bound_weight"] * (
                interval.square() * ~e
            ).sum() / (~e).sum().clamp_min(1)
            if task == "precision":
                loss = loss + p["precision_shrink"] * pred.square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite interval loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        if not complete:
            break
        m = metrics(v.value, v.relation, infer(model, vx, stats, device))
        key = (m["selection_risk"], m["rmse_exact"])
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=m))
        if best_key is None or key < best_key:
            best_key = key
            best_epoch = epoch
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        if epoch >= p["min_epochs"] and epoch - best_epoch >= p["patience"]:
            break
    if best is None:
        raise ValueError("no complete epoch")
    model.load_state_dict(best)
    vp = infer(model, vx, stats, device)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(best, out / "model.pt")
    write_json(out / "normalization.json", stats)
    pd.DataFrame(dict(record_id=v.record_id, prediction=vp)).to_parquet(
        out / "validation_predictions.parquet", index=False
    )
    r = dict(
        schema="minimol_davis_model_v1",
        task=task,
        kind=kind,
        seed=seed,
        parameters=sum(w.numel() for w in model.parameters()),
        device=device,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        partial_steps_discarded=partial,
        fit_seconds=time.monotonic() - started,
        history=history,
        validation=metrics(v.value, v.relation, vp),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        rdkit_version=rdBase.rdkitVersion,
        protocol_sha256=sha256_file(protocol_path),
        data_report_sha256=sha256_file(root / "report.json"),
        files={name: sha256_file(out / name) for name in ["model.pt", "normalization.json"]},
        rights="LOCAL_USE",
        test_labels_read=False,
        publication=False,
        scope=dr["scope"],
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_davis_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
        or r["rdkit_version"] != rdBase.rdkitVersion
    ):
        raise ValueError("Davis model/runtime/library identity changed")
    for name in ["model.pt", "normalization.json"]:
        if sha256_file(root / name) != r["files"][name]:
            raise ValueError("Davis inference artifact changed")
    model = network(r["task"], r["kind"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), r


def predict(run, records):
    setup("cpu")
    model, stats, r = runtime(run)
    task = r["task"]
    assay = data.BIND_ASSAY if task == "bind" else data.PRECISION_ASSAY
    if not records or any(x.get("assay_id") != assay for x in records):
        raise ValueError("explicit matched Davis assay required")
    mol = molecule_features([x["smiles"] for x in records])
    mean = np.array(stats["protein_mean"], np.float32)
    scale = np.array(stats["protein_scale"], np.float32)
    if task == "bind":
        arrays = [mol, (protein_features([x["protein_sequence"] for x in records]) - mean) / scale]
    else:
        wt = [x["protein_wt"] for x in records]
        mut = [x["protein_mut"] for x in records]
        positions = []
        for w, m in zip(wt, mut, strict=True):
            if len(w) != len(m):
                raise ValueError("matched equal-length WT/mutant required")
            changed = [i for i, (a, b) in enumerate(zip(w, m, strict=True)) if a != b]
            if len(changed) > 1:
                raise ValueError("only one canonical point mutation supported")
            positions.append(changed[0] if changed else 0)
        arrays = [
            mol,
            np.concatenate(
                [(protein_features(wt) - mean) / scale, local_features(wt, positions)], 1
            ),
            np.concatenate(
                [(protein_features(mut) - mean) / scale, local_features(mut, positions)], 1
            ),
        ]
    values = infer(model, arrays, stats)
    return [
        dict(
            prediction=float(v),
            units="pKd" if task == "bind" else "delta_pKd_mutant_minus_WT",
            assay_id=assay,
            scope="assay-specific research estimate,not binding probability or clinical response",
        )
        for v in values
    ]


def controls(protocol_path, out):
    p, root, r, _ = protocol(protocol_path)
    t, v = [pd.read_parquet(root / f"{s}.parquet") for s in ["train", "validation"]]
    exact = t.loc[t.relation.eq("=")]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    if p["task"] == "bind":
        constant = float(exact.value.mean())
        pred = {"constant": np.full(len(v), constant)}
        parameters = dict(constant=1)
        payload = dict(constant=constant)
    else:
        means = exact.groupby("mutation").value.mean().to_dict()
        pred = {
            "zero": np.zeros(len(v)),
            "mutation_mean": v.mutation.map(means).fillna(0).to_numpy(float),
        }
        parameters = dict(zero=0, mutation_mean=len(means))
        payload = dict(mutation_mean=means)
    write_json(out / "parameters.json", payload)
    result = dict(
        schema="minimol_davis_controls_v1",
        task=p["task"],
        validation={name: metrics(v.value, v.relation, values) for name, values in pred.items()},
        parameters=parameters,
        protocol_sha256=sha256_file(protocol_path),
        parameters_sha256=sha256_file(out / "parameters.json"),
        code_sha256=sha256_file(__file__),
        test_labels_read=False,
    )
    write_json(out / "report.json", result)
    return result


def evaluate(protocol_path, runs, controls_path, out, neural_controls=None):
    setup("cpu")
    p, root, dr, entities = protocol(protocol_path)
    loaded = [runtime(run) for run in runs]
    if (
        len(loaded) != 3
        or [r["seed"] for _, _, r in loaded] != SEEDS
        or any(
            r["task"] != p["task"] or r["protocol_sha256"] != sha256_file(protocol_path)
            for _, _, r in loaded
        )
    ):
        raise ValueError("all fixed matched seeds required")
    controls_path = workspace_path(controls_path, "artifacts")
    cr = read_json(controls_path / "report.json")
    if (
        cr["code_sha256"] != sha256_file(__file__)
        or cr["protocol_sha256"] != sha256_file(protocol_path)
        or sha256_file(controls_path / "parameters.json") != cr["parameters_sha256"]
    ):
        raise ValueError("control identity changed")
    controls_parameters = read_json(controls_path / "parameters.json")
    extra = []
    for run in neural_controls or []:
        model, stats, r = runtime(run)
        if (
            r["task"] != p["task"]
            or r["protocol_sha256"] != sha256_file(protocol_path)
            or r["kind"] not in ["linear", "ligand_only"]
        ):
            raise ValueError("fixed matched ablation control required")
        extra.append((run, model, stats, r))
    gate_reference = cr["validation"]["constant" if p["task"] == "bind" else "zero"][
        "selection_risk"
    ]
    mean_risk = float(np.mean([r["validation"]["selection_risk"] for _, _, r in loaded]))
    gate = mean_risk < gate_reference
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    lock = dict(
        schema="minimol_davis_assessment_lock_v1",
        protocol_sha256=sha256_file(protocol_path),
        model_reports={
            str(run): sha256_file(Path(run) / "report.json")
            for run in list(runs) + list(neural_controls or [])
        },
        controls_sha256=sha256_file(controls_path / "report.json"),
        code_sha256=sha256_file(__file__),
        weights=p["ensemble_weights"],
        validation_gate_passed=gate,
        mean_validation_risk=mean_risk,
        reference_validation_risk=gate_reference,
    )
    write_json(out / "lock.json", lock)
    if not gate:
        report = dict(
            schema="minimol_davis_assessment_v1",
            status="NO_GO_TEST_LABELS_NOT_OPENED",
            task=p["task"],
            validation_gate=lock,
            publication=False,
        )
        write_json(out / "report.json", report)
        return report
    frame = pd.read_parquet(root / "test_inputs.parquet")
    pred = {
        f"seed{r['seed']}": infer(model, inputs(frame, entities, stats, p["task"]), stats)
        for model, stats, r in loaded
    }
    pred["ensemble"] = np.mean(list(pred.values()), axis=0)
    for _, model, stats, r in extra:
        pred[r["kind"]] = infer(model, inputs(frame, entities, stats, p["task"]), stats)
    if p["task"] == "bind":
        pred["constant"] = np.full(len(frame), controls_parameters["constant"])
    else:
        pred["zero"] = np.zeros(len(frame))
        pred["mutation_mean"] = (
            frame.mutation.map(controls_parameters["mutation_mean"]).fillna(0).to_numpy(float)
        )
    pd.DataFrame(dict(record_id=frame.record_id, **pred)).to_parquet(
        out / "predictions_before_labels.parquet", index=False
    )
    targets = pd.read_parquet(root / "test_labels.parquet")
    if targets.record_id.tolist() != frame.record_id.tolist():
        raise ValueError("heldout input/target order mismatch")
    result = {name: metrics(targets.value, targets.relation, guess) for name, guess in pred.items()}
    exact = targets.relation.eq("=").to_numpy()
    groups = frame.compound_group.to_numpy()
    rng = np.random.default_rng(20261203)
    comparisons = {}
    for name in [x for x in pred if x not in [f"seed{s}" for s in SEEDS] + ["ensemble"]]:
        df = pd.DataFrame(
            dict(
                group=groups[exact],
                delta=abs(pred["ensemble"][exact] - targets.value.to_numpy(float)[exact])
                - abs(pred[name][exact] - targets.value.to_numpy(float)[exact]),
            )
        )
        sums = df.groupby("group").delta.agg(["sum", "count"]).to_numpy(float)
        ix = rng.integers(len(sums), size=(1000, len(sums)))
        draws = sums[ix, 0].sum(1) / sums[ix, 1].sum(1)
        comparisons[name] = dict(
            ensemble_minus_control_exact_MAE=float(df.delta.mean()),
            scaffold_bootstrap_CI95=np.quantile(draws, [0.025, 0.975]).tolist(),
            groups=len(sums),
        )
    report = dict(
        schema="minimol_davis_assessment_v1",
        status="ASSESSED_FROZEN_MODELS",
        task=p["task"],
        metrics=result,
        comparisons=comparisons,
        counts=dr["counts"],
        single_parameters=loaded[0][2]["parameters"],
        ensemble_parameters=sum(r["parameters"] for _, _, r in loaded),
        validation_gate=lock,
        code_sha256=sha256_file(__file__),
        scope=dr["scope"],
        no_test_selection=True,
        source_ingestion_label_QC=True,
        publication=False,
    )
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["train", "controls"]:
        q = sub.add_parser(name)
        q.add_argument("protocol")
        q.add_argument("--out", required=True)
        if name == "train":
            q.add_argument("--seed", type=int, choices=SEEDS, required=True)
            q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
            q.add_argument("--seconds", type=int, default=120)
            q.add_argument("--kind", choices=["fusion", "ligand_only", "linear", "potential"])
    e = sub.add_parser("evaluate")
    e.add_argument("protocol")
    e.add_argument("--runs", nargs=3, required=True)
    e.add_argument("--controls", required=True)
    e.add_argument("--neural-controls", nargs="*")
    e.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("run")
    args = p.parse_args(argv)
    if args.command == "train":
        result = train(
            args.protocol,
            args.out,
            seed=args.seed,
            device=args.device,
            seconds=args.seconds,
            kind=args.kind,
        )
    elif args.command == "controls":
        result = controls(args.protocol, args.out)
    elif args.command == "evaluate":
        result = evaluate(args.protocol, args.runs, args.controls, args.out, args.neural_controls)
    else:
        result = dict(status="VERIFIED_DAVIS_MODEL", parameters=runtime(args.run)[2]["parameters"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
