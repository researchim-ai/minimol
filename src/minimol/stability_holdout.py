"""One frozen stability TEST evaluation: persisted predictions before numeric labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from minimol.agent_rna import sha
from minimol.carbon_lab import write

CONFIG = Path("configs/research/stability_holdout_v1.json")


def checked_config():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"frozen holdout inputs/runtime changed: {path}")
    cv = json.loads(Path(c["cv_report"]).read_text())
    verification = json.loads(Path(c["cv_verification"]).read_text())
    if not cv["gate"]["passed"] or verification["status"] != "PASS":
        raise ValueError("TRAIN-only CV and independent replay must pass before TEST")
    return c


def predict():
    from minimol.fluoro_data import reconstruct
    from minimol.fluoro_model import feature
    from minimol.fluoro_projection import physical
    from minimol.lab_runtime import numeric_predict
    from minimol.protein_stability_inference import predict as original_predict
    from minimol.stability_router import predict as router_predict

    c = checked_config()
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    rows = json.loads(Path(c["test_rows"]).read_text())
    split = json.loads(Path(c["split_lock"]).read_text())
    assays = {key for key, role in split["roles"].items() if role == "test"}
    if len(assays) != 12 or len(rows) != c["expected_rows"] or {r["assay"] for r in rows} != assays:
        raise ValueError("exact reserved TEST cohort required")
    records = []
    dense = []
    keys = set()
    for i, row in enumerate(rows):
        key = (row["assay"], row["mutant"])
        if key in keys:
            raise ValueError("duplicate TEST mutation")
        keys.add(key)
        ref = split["assays"][row["assay"]]["target_seq"]
        seq, positions = reconstruct(ref, row["mutant"])
        if (
            hashlib.sha256(seq.encode()).hexdigest() != row["sequence_sha256"]
            or len(positions) != row["mutation_count"]
        ):
            raise ValueError("TEST input reconstruction mismatch")
        records.append(dict(id=str(i), reference=ref, variant=seq))
        dense.append(feature(ref, seq))
    write(
        root / "input_lock.json",
        dict(
            protocol_sha256=sha(CONFIG),
            rows=rows,
            assays=sorted(assays),
            labels_explicitly_requested=False,
            arrow_byte_isolation_guaranteed=False,
        ),
    )
    values = {name: [] for name in ["router", "original_mlp_mean", "original_mlp_seed11"]}
    for start in range(0, len(records), c["inference_batch"]):
        batch = records[start : start + c["inference_batch"]]
        values["router"].extend(r["stability_score"] for r in router_predict(c["bundle"], batch))
        values["original_mlp_mean"].extend(
            r["stability_score"] for r in original_predict(c["original_run"], batch, "mean")
        )
        values["original_mlp_seed11"].extend(
            r["stability_score"] for r in original_predict(c["original_run"], batch, "seed11")
        )
    x = physical(np.stack(dense))
    for name in ["ridge", "extra_trees"]:
        with np.load(Path(c["original_run"]) / f"{name}.npz", allow_pickle=False) as arrays:
            values[name] = numeric_predict(
                arrays, x, "linear" if name == "ridge" else "extra_trees", False
            )
    values = {k: np.asarray(v, dtype=float) for k, v in values.items()}
    if set(values) != set(c["methods"]) or not all(
        v.shape == (len(rows),) and np.isfinite(v).all() for v in values.values()
    ):
        raise ValueError("all preregistered predictions must be finite and complete")
    np.savez_compressed(root / "predictions.npz", **values)
    write(
        root / "prediction_lock.json",
        dict(
            protocol_sha256=sha(CONFIG),
            input_lock_sha256=sha(root / "input_lock.json"),
            predictions_sha256=sha(root / "predictions.npz"),
            methods=c["methods"],
            labels_explicitly_requested=False,
            training_fits=0,
        ),
    )
    print(
        json.dumps(dict(stage="PREDICTIONS_FROZEN", rows=len(rows), methods=len(values))),
        flush=True,
    )


def prediction_proof(root):
    root = Path(root)
    proof = json.loads((root / "prediction_lock.json").read_text())
    if (
        proof["protocol_sha256"] != sha(CONFIG)
        or proof["input_lock_sha256"] != sha(root / "input_lock.json")
        or proof["predictions_sha256"] != sha(root / "predictions.npz")
    ):
        raise ValueError("frozen TEST prediction proof changed")
    return proof


def assess():
    from minimol.fluoro_data import selected_table
    from minimol.protein_stability import metrics

    c = checked_config()
    root = Path(c["out"])
    prediction_proof(root)
    inputs = json.loads((root / "input_lock.json").read_text())
    rows = inputs["rows"]
    # An exclusive attempt event prevents a second assessment or silent label reread.
    write(
        root / "assessment_started.json",
        dict(
            protocol_sha256=sha(CONFIG),
            predictions_sha256=sha(root / "predictions.npz"),
            state="TEST_LABEL_ACCESS_ATTEMPT_STARTED",
        ),
    )
    source = json.loads(Path(c["source_manifest"]).read_text())["sources"][0]
    labels = selected_table(
        [r["path"] for r in source["assets"]], inputs["assays"], ["DMS_id", "mutant", "DMS_score"]
    )
    target = {(r.DMS_id, r.mutant): float(r.DMS_score) for r in labels.itertuples()}
    keys = {(r["assay"], r["mutant"]) for r in rows}
    if len(labels) != len(rows) or len(target) != len(labels) or set(target) != keys:
        raise ValueError("exact TEST target cohort mismatch; attempt remains consumed")
    y = np.array([target[(r["assay"], r["mutant"])] for r in rows], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("finite measured TEST targets required")
    np.save(root / "targets.npy", y)
    a = np.array([r["assay"] for r in rows])
    n = np.array([r["mutation_count"] for r in rows])
    with np.load(root / "predictions.npz", allow_pickle=False) as z:
        reports = {k: metrics(y, z[k], a) for k in c["methods"]}
        by_count = {
            str(count): {
                k: metrics(y[n == count], z[k][n == count], a[n == count]) for k in c["methods"]
            }
            for count in sorted(set(n))
        }
    candidate, baseline = reports["router"], reports["ridge"]
    gate = bool(
        candidate["macro_mae"] < baseline["macro_mae"]
        and candidate["macro_spearman"] >= baseline["macro_spearman"] - c["rho_tolerance"]
    )
    paired = {}
    for baseline_name in ["ridge", "extra_trees", "original_mlp_mean", "original_mlp_seed11"]:
        base = reports[baseline_name]["per_assay"]
        router = reports["router"]["per_assay"]
        delta = np.array([router[k]["mae"] - base[k]["mae"] for k in sorted(router)])
        rng = np.random.default_rng(c["bootstrap_seed"])
        boot = delta[rng.integers(len(delta), size=(c["bootstrap_draws"], len(delta)))].mean(axis=1)
        paired[baseline_name] = dict(
            mean_mae_delta=float(delta.mean()),
            mae_proteins_better=int((delta < 0).sum()),
            proteins=len(delta),
            descriptive_protein_bootstrap_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            spearman_proteins_better=sum(router[k]["spearman"] > base[k]["spearman"] for k in base),
        )
    write(
        root / "assessment.json",
        dict(
            schema="minimol_stability_reserved_test_v1",
            reports=reports,
            by_mutation_count=by_count,
            observed_primary_gate_passed=gate,
            paired=paired,
            protocol_sha256=sha(CONFIG),
            prediction_lock_sha256=sha(root / "prediction_lock.json"),
            rows=len(rows),
            proteins=len(set(a)),
            test_assessed=True,
            test_now_consumed=True,
            training_fits=0,
            release_promoted=False,
            scope="Same-study reserved proteins, edit-similarity screened; not a family-heldout or independent-lab benchmark. Bootstrap is descriptive, not a formal noninferiority test.",
        ),
    )
    write(root / "completion.json", dict(status="TEST_ASSESSED_COHORT_CONSUMED"))
    write(
        root / "manifest.json", dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    )
    print(
        json.dumps(
            dict(
                gate=gate,
                macro={k: (v["macro_mae"], v["macro_spearman"]) for k, v in reports.items()},
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "assess"])
    args = parser.parse_args()
    predict() if args.stage == "predict" else assess()


if __name__ == "__main__":
    main()
