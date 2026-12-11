"""Independent rank-metric and native CPU/control replay; no TEST numeric queries."""

import json

import numpy as np
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.lab_runtime import numeric_predict
from minimol.protein_stability_inference import checked_run, predict


def run():
    root, report = checked_run("artifacts/protein_stability_v1/run")
    data = root.parent / "data"
    prep = json.loads((data / "prepared.json").read_text())
    if sha(data / "prepared.json") != report["prepared_sha256"]:
        raise ValueError("prepared manifest changed")
    for name, digest in prep["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared data changed")
    y = np.load(data / "validation_targets.npy")
    a = np.load(data / "validation_assays.npy")
    x = np.load(data / "validation_features.npy")
    errors = {}
    with np.load(root / "validation_predictions.npz", allow_pickle=False) as archive:
        for name in archive.files:
            pred = archive[name]
            corrs = []
            for assay in sorted(set(a)):
                mask = a == assay
                corr = (
                    float(np.corrcoef(rankdata(y[mask]), rankdata(pred[mask]))[0, 1])
                    if np.ptp(pred[mask]) > 0
                    else None
                )
                expected = report["reports"][name]["per_assay"][str(assay)]
                if corr is not None:
                    if abs(corr - expected["spearman"]) > 1e-10:
                        raise ValueError("independent per-protein metric mismatch")
                    corrs.append(corr)
                elif expected["spearman"] is not None:
                    raise ValueError("constant predictor correlation is undefined")
                if (
                    abs(float(np.abs(y[mask].astype(float) - pred[mask]).mean()) - expected["mae"])
                    > 1e-7
                ):
                    raise ValueError("per-protein MAE mismatch")
            if (
                corrs
                and abs(float(np.mean(corrs)) - report["reports"][name]["macro_spearman"]) > 1e-10
            ):
                raise ValueError("macro metric mismatch")
        rows = json.loads((data / "validation_rows.json").read_text())
        split = json.loads((data / "split_lock.json").read_text())
        # Distributed over the full validation input order, not only one protein.
        indices = np.linspace(0, len(rows) - 1, 48, dtype=int)
        records = []
        for i in indices:
            row = rows[i]
            ref = split["assays"][row["assay"]]["target_seq"]
            seq, _ = reconstruct(ref, row["mutant"])
            records.append(dict(id=str(i), reference=ref, variant=seq))
        for profile, name in [("seed11", "mlp_seed11"), ("mean", "mlp_mean")]:
            result = predict(root, records, profile)
            values = np.array([r["stability_score"] for r in result])
            error = float(np.max(np.abs(values - archive[name][indices])))
            if error > 1e-5:
                raise ValueError("CPU/CUDA feature/weight replay mismatch")
            errors[profile] = error
        for name in ["ridge", "extra_trees"]:
            with np.load(root / f"{name}.npz", allow_pickle=False) as arrays:
                values = numeric_predict(
                    arrays, x, "linear" if name == "ridge" else "extra_trees", False
                )
            error = float(np.max(np.abs(values - archive[name])))
            if error > 1e-5:
                raise ValueError("cached control replay mismatch")
            errors[name] = error
    write(
        root.parent / "verification.json",
        dict(
            status="PASS",
            methods=len(report["reports"]),
            proteins=len(set(a)),
            native_records=len(indices),
            max_abs_errors=errors,
            test_labels_requested=False,
            checker_sha256=sha(__file__),
            run_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(json.dumps(errors))


if __name__ == "__main__":
    run()
