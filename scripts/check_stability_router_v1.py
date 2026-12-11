"""Independent exploratory-router metric/native replay; no new fits/TEST access."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.stability_router import predict


def run():
    config = Path("configs/research/stability_router_v1.json")
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("router hypothesis/input changed")
    root = Path(c["out"])
    assessment = json.loads((root / "assessment.json").read_text())
    if assessment["protocol_sha256"] != sha(config):
        raise ValueError("router protocol changed")
    y = np.load(c["validation_targets"]).astype(float)
    a = np.load(c["validation_assays"])
    rows = json.loads(Path(c["validation_rows"]).read_text())
    count = np.array([v["mutation_count"] for v in rows])
    stored = np.load(root / "validation_predictions.npy")
    with np.load(Path(c["candidate_run"]) / "validation_predictions.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(stored, np.where(count == 1, z["additive_mean"], z["ridge"]))
    maes = []
    corrs = []
    deltas = []
    wins = 0
    for assay in sorted(set(a)):
        mask = a == assay
        mae = float(np.abs(y[mask] - stored[mask]).mean())
        rho = float(np.corrcoef(rankdata(y[mask]), rankdata(stored[mask]))[0, 1])
        expected = assessment["metrics"]["per_assay"][str(assay)]
        if abs(mae - expected["mae"]) > 1e-10 or abs(rho - expected["spearman"]) > 1e-10:
            raise ValueError("independent router metrics differ")
        maes.append(mae)
        corrs.append(rho)
        baseline = assessment["ridge"]["per_assay"][str(assay)]["mae"]
        deltas.append(mae - baseline)
        wins += mae < baseline
    if abs(float(np.mean(maes)) - assessment["metrics"]["macro_mae"]) > 1e-10:
        raise ValueError("macro error differs")
    if abs(float(np.mean(corrs)) - assessment["metrics"]["macro_spearman"]) > 1e-10:
        raise ValueError("macro rank differs")
    data = Path("artifacts/protein_stability_v1/data")
    lock = json.loads((data / "split_lock.json").read_text())
    ids = np.linspace(0, len(rows) - 1, 96, dtype=int)
    records = []
    for i in ids:
        row = rows[i]
        ref = lock["assays"][row["assay"]]["target_seq"]
        seq, _ = reconstruct(ref, row["mutant"])
        records.append(dict(id=str(i), reference=ref, variant=seq))
    result = predict(root / "bundle", records)
    error = float(np.max(np.abs(np.array([v["stability_score"] for v in result]) - stored[ids])))
    if error > 1e-5:
        raise ValueError("router native replay differs")
    delta = np.array(deltas)
    rng = np.random.default_rng(20261208)
    boot = delta[rng.integers(len(delta), size=(20000, len(delta)))].mean(axis=1)
    write(
        root / "verification.json",
        dict(
            status="PASS",
            proteins=len(maes),
            native_records=len(records),
            native_max_abs_error=error,
            mae_proteins_better_than_ridge=int(wins),
            exploratory_protein_bootstrap_mae_delta_interval=np.quantile(
                boot, [0.025, 0.975]
            ).tolist(),
            bootstrap_seed=20261208,
            bootstrap_draws=20000,
            post_outcome_exploratory=True,
            test_assessed=False,
            new_training_fits=0,
            checker_sha256=sha(__file__),
            bundle_manifest_sha256=sha(root / "bundle/manifest.json"),
        ),
    )
    print(
        json.dumps(
            dict(
                error=error,
                proteins_better_mae=int(wins),
                mae_delta_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            )
        )
    )


if __name__ == "__main__":
    run()
