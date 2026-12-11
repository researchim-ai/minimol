"""Independent frozen TEST metric replay from cached targets; no source-label reread."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.stability_holdout import checked_config, prediction_proof
from minimol.stability_router import predict


def run():
    c = checked_config()
    root = Path(c["out"])
    prediction_proof(root)
    manifest = json.loads((root / "manifest_finalized.json").read_text())
    for name, digest in manifest["files"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError("frozen assessment payload changed")
    assessment = json.loads((root / "assessment.json").read_text())
    if assessment["protocol_sha256"] != sha("configs/research/stability_holdout_v1.json"):
        raise ValueError("executed TEST protocol changed")
    rows = json.loads((root / "input_lock.json").read_text())["rows"]
    y = np.load(root / "targets.npy")
    a = np.array([r["assay"] for r in rows])
    split = json.loads(Path(c["split_lock"]).read_text())
    if {r["assay"] for r in rows} != {k for k, v in split["roles"].items() if v == "test"}:
        raise ValueError("exact reserved cohort differs")
    with np.load(root / "predictions.npz", allow_pickle=False) as archive:
        for name in c["methods"]:
            maes = []
            corrs = []
            for assay in sorted(set(a)):
                mask = a == assay
                mae = float(np.abs(y[mask] - archive[name][mask]).mean())
                corr = float(np.corrcoef(rankdata(y[mask]), rankdata(archive[name][mask]))[0, 1])
                expected = assessment["reports"][name]["per_assay"][str(assay)]
                if abs(mae - expected["mae"]) > 1e-10 or abs(corr - expected["spearman"]) > 1e-10:
                    raise ValueError("independent TEST per-protein metric mismatch")
                maes.append(mae)
                corrs.append(corr)
            expected = assessment["reports"][name]
            if (
                abs(float(np.mean(maes)) - expected["macro_mae"]) > 1e-10
                or abs(float(np.mean(corrs)) - expected["macro_spearman"]) > 1e-10
            ):
                raise ValueError("independent TEST aggregate metric mismatch")
        reports = assessment["reports"]
        router = reports["router"]
        ridge = reports["ridge"]
        gate = (
            router["macro_mae"] < ridge["macro_mae"]
            and router["macro_spearman"] >= ridge["macro_spearman"] - 0.01
        )
        if bool(gate) != assessment["observed_primary_gate_passed"]:
            raise ValueError("TEST gate mismatch")
        # Distributed native replay includes both single and double substitutions.
        ids = np.linspace(0, len(rows) - 1, 128, dtype=int)
        records = []
        for i in ids:
            row = rows[i]
            ref = split["assays"][row["assay"]]["target_seq"]
            seq, _ = reconstruct(ref, row["mutant"])
            records.append(dict(id=str(i), reference=ref, variant=seq))
        native = predict(c["bundle"], records)
        error = float(
            np.max(
                np.abs(np.array([r["stability_score"] for r in native]) - archive["router"][ids])
            )
        )
        if error > 1e-5:
            raise ValueError("TEST native replay differs")
    write(
        root / "verification.json",
        dict(
            status="PASS",
            methods=len(c["methods"]),
            proteins=len(set(a)),
            rows=len(y),
            native_records=len(ids),
            native_max_abs_error=error,
            training_fits=0,
            new_raw_label_queries=0,
            test_now_consumed=True,
            checker_sha256=sha(__file__),
            assessment_sha256=sha(root / "assessment.json"),
            prediction_lock_sha256=sha(root / "prediction_lock.json"),
        ),
    )
    print(json.dumps(dict(gate=bool(gate), native_error=error)))


if __name__ == "__main__":
    run()
