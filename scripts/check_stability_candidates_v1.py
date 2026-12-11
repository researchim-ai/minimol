"""Independent development metrics/native replay and TRAIN fit diagnostics only."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.protein_stability import metrics
from minimol.stability_candidate_inference import checked_run, predict


def run():
    cpath = Path("configs/research/stability_candidates_v1.json")
    c = json.loads(cpath.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen input/source changed")
    root, report = checked_run(c["out"])
    if report["protocol_sha256"] != sha(cpath):
        raise ValueError("protocol changed")
    data = Path(c["data"])
    lock = json.loads((data / "split_lock.json").read_text())
    y = np.load(data / "validation_targets.npy")
    a = np.load(data / "validation_assays.npy")
    rows = json.loads((data / "validation_rows.json").read_text())
    mutation_count = np.array([row["mutation_count"] for row in rows])
    differences = {}
    per_count = {}
    native_errors = {}
    with np.load(root / "validation_predictions.npz", allow_pickle=False) as archive:
        for name in archive.files:
            pred = archive[name]
            corrs = []
            for assay in np.unique(a):
                mask = a == assay
                corr = float(np.corrcoef(rankdata(y[mask]), rankdata(pred[mask]))[0, 1])
                expected = report["reports"][name]["per_assay"][str(assay)]
                if abs(corr - expected["spearman"]) > 1e-10:
                    raise ValueError("independent rank replay failed")
                error = float(np.abs(y[mask].astype(float) - pred[mask]).mean())
                if abs(error - expected["mae"]) > 1e-10:
                    raise ValueError("independent error replay failed")
                corrs.append(corr)
            if abs(float(np.mean(corrs)) - report["reports"][name]["macro_spearman"]) > 1e-10:
                raise ValueError("protein macro replay failed")
            per_count[name] = {
                str(n): metrics(
                    y[mutation_count == n], pred[mutation_count == n], a[mutation_count == n]
                )
                for n in np.unique(mutation_count)
            }
        # Fixed selection gate independently expressed, not imported from training.
        ridge = report["reports"]["ridge"]
        eligible = [
            name
            for name in ["residual_mean", "additive_mean"]
            if report["reports"][name]["macro_mae"] < ridge["macro_mae"]
            and report["reports"][name]["macro_spearman"] >= ridge["macro_spearman"] - 0.01
        ]
        selected = (
            min(eligible, key=lambda k: report["reports"][k]["macro_mae"]) if eligible else None
        )
        if selected != report["selected_candidate"]:
            raise ValueError("candidate gate mismatch")
        indices = np.linspace(0, len(rows) - 1, 48, dtype=int)
        inputs = []
        for i in indices:
            row = rows[i]
            ref = lock["assays"][row["assay"]]["target_seq"]
            seq, _ = reconstruct(ref, row["mutant"])
            inputs.append(dict(id=str(i), reference=ref, variant=seq))
        for profile in ["additive-seed11", "additive-mean", "residual-seed11", "residual-mean"]:
            result = predict(root, inputs, profile)
            values = np.array([v["stability_score"] for v in result])
            name = profile.replace("-", "_")
            error = float(np.max(np.abs(values - archive[name][indices])))
            if error > 1e-5:
                raise ValueError("native CPU/GPU replay failed")
            native_errors[profile] = error
        # Exploratory paired deltas; development proteins, not confirmatory TEST statistics.
        for arm in ["additive_mean", "residual_mean"]:
            p = report["reports"][arm]["per_assay"]
            b = ridge["per_assay"]
            differences[arm] = dict(
                proteins_better_mae=sum(p[k]["mae"] < b[k]["mae"] for k in p),
                proteins_better_rho=sum(p[k]["spearman"] > b[k]["spearman"] for k in p),
                proteins=len(p),
                macro_mae_delta=report["reports"][arm]["macro_mae"] - ridge["macro_mae"],
            )
    # TRAIN subset stratified over all40proteins. Diagnostic only; no new fit/selection.
    train_rows = json.loads((data / "train_rows.json").read_text())
    train_y = np.load(data / "train_targets.npy")
    train_a = np.load(data / "train_assays.npy")
    sampled = []
    for assay in sorted(set(train_a)):
        ids = np.flatnonzero(train_a == assay)
        sampled.extend(ids[np.linspace(0, len(ids) - 1, min(64, len(ids)), dtype=int)].tolist())
    inputs = []
    for i in sampled:
        row = train_rows[i]
        ref = lock["assays"][row["assay"]]["target_seq"]
        seq, _ = reconstruct(ref, row["mutant"])
        inputs.append(dict(id=str(i), reference=ref, variant=seq))
    train_metrics = {}
    for profile in ["additive-mean", "residual-mean"]:
        result = predict(root, inputs, profile)
        train_metrics[profile] = metrics(
            train_y[sampled], np.array([v["stability_score"] for v in result]), train_a[sampled]
        )
    write(
        root.parent / "verification.json",
        dict(
            status="PASS",
            methods=len(report["reports"]),
            native_records=len(indices),
            native_max_abs_errors=native_errors,
            development_by_mutation_count=per_count,
            paired_development_deltas=differences,
            sampled_train_diagnostic=train_metrics,
            sampled_train_rows=len(sampled),
            test_assessed=False,
            raw_shards_accessed=False,
            checker_sha256=sha(__file__),
            run_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(
        json.dumps(
            dict(
                native_errors=native_errors,
                paired=differences,
                train={k: (v["macro_mae"], v["macro_spearman"]) for k, v in train_metrics.items()},
            )
        )
    )


if __name__ == "__main__":
    run()
