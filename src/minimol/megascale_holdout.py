"""Frozen evaluation of the TRAIN-CV candidate on the new14-reference holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from minimol.agent_rna import sha
from minimol.carbon_lab import write

CONFIG = Path("configs/research/megascale_holdout_v1.json")


def checked_config():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"frozen holdout source/model changed:{path}")
    cv = json.loads(Path(c["cv_report"]).read_text())
    verification = json.loads(Path(c["cv_verification"]).read_text())
    data = json.loads(Path(c["data_verification"]).read_text())
    if not cv["validation_advance"] or verification["status"] != "PASS" or data["status"] != "PASS":
        raise ValueError("verified advancing candidate and source cohort required")
    return c


def prediction_proof(root):
    root = Path(root)
    proof = json.loads((root / "prediction_lock.json").read_text())
    if (
        proof["protocol_sha256"] != sha(CONFIG)
        or proof["input_lock_sha256"] != sha(root / "input_lock.json")
        or proof["predictions_sha256"] != sha(root / "predictions.npz")
    ):
        raise ValueError("frozen holdout prediction proof changed")
    with np.load(root / "predictions.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != set(proof["methods"]) or not all(
            arrays[k].shape == (proof["rows"],) and np.isfinite(arrays[k]).all()
            for k in arrays.files
        ):
            raise ValueError("complete finite preregistered predictions required")
    return proof


def predict():
    import torch

    from minimol.fluoro_data import reconstruct
    from minimol.fluoro_model import feature
    from minimol.fluoro_projection import physical
    from minimol.lab_runtime import numeric_predict
    from minimol.megascale_candidate import load
    from minimol.megascale_candidate import predict as candidate_predict
    from minimol.stability_candidates import additive_network, site_features

    c = checked_config()
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    _, model, _ = load(c["candidate"])
    if model["parameters"] != 42077 or model["method"] != "residual0.5":
        raise ValueError("fixed42k residual0.5 candidate required")
    lock = json.loads(Path(c["split_lock"]).read_text())
    assays = {key for key, role in lock["roles"].items() if role == "test"}
    table = pq.read_table(c["test_inputs"])
    if any(key in table.column_names for key in ["ddG_ML", "dG_ML", "ddg_score"]):
        raise ValueError("TEST inputs must not contain targets")
    rows = table.to_pylist()
    if (
        len(rows) != c["expected_rows"]
        or len(assays) != 14
        or {r["reference_id"] for r in rows} != assays
    ):
        raise ValueError("exact new14reference TEST cohort required")
    records = []
    dense = []
    sites = []
    masks = []
    keys = set()
    for i, row in enumerate(rows):
        key = (row["reference_id"], row["variant"])
        if key in keys or row["role"] != "test":
            raise ValueError("unique frozen TEST variants required")
        keys.add(key)
        reference = lock["references"][row["reference_id"]]["reference"]
        sequence, positions = reconstruct(reference, row["mutant"])
        if (
            sequence != row["variant"]
            or hashlib.sha256(sequence.encode()).hexdigest() != row["sequence_sha256"]
            or len(positions) != row["mutation_count"]
        ):
            raise ValueError("frozen TEST reconstruction differs")
        records.append(dict(id=str(i), reference=reference, variant=sequence))
        dense.append(feature(reference, sequence))
        s, m = site_features(reference, sequence)
        sites.append(s)
        masks.append(m)
    write(
        root / "input_lock.json",
        dict(
            protocol_sha256=sha(CONFIG),
            rows=rows,
            assays=sorted(assays),
            numeric_targets_requested=False,
            arrow_byte_label_isolation=False,
        ),
    )
    values = []
    for start in range(0, len(records), c["batch"]):
        values.extend(
            r["stability_score"]
            for r in candidate_predict(c["candidate"], records[start : start + c["batch"]])
        )
    predictions = dict(candidate=np.asarray(values, float))
    x = physical(np.stack(dense))
    for name in ["ridge", "extra_trees"]:
        with np.load(Path(c["controls"]) / f"{name}.npz", allow_pickle=False) as arrays:
            predictions[name] = numeric_predict(
                arrays, x, "linear" if name == "ridge" else "extra_trees", False
            )
    previous = json.loads((Path(c["controls"]) / "report.json").read_text())
    torch.set_num_threads(2)
    x = torch.from_numpy(np.stack(sites))
    mask = torch.from_numpy(np.stack(masks))
    means = []
    for seed in [11, 29, 47]:
        net = additive_network().eval()
        net.load_state_dict(
            torch.load(
                Path(c["controls"]) / f"additive_seed{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        parts = []
        with torch.inference_mode():
            for start in range(0, len(records), c["batch"]):
                parts.append(
                    net(x[start : start + c["batch"]], mask[start : start + c["batch"]]).numpy()
                )
        means.append(np.concatenate(parts) * previous["train_scale"])
    predictions["additive_mean"] = np.mean(means, axis=0)
    if set(predictions) != set(c["methods"]) or not all(
        p.shape == (len(rows),) and np.isfinite(p).all() for p in predictions.values()
    ):
        raise ValueError("complete fixed-method predictions required")
    np.savez_compressed(root / "predictions.npz", **predictions)
    write(
        root / "prediction_lock.json",
        dict(
            protocol_sha256=sha(CONFIG),
            input_lock_sha256=sha(root / "input_lock.json"),
            predictions_sha256=sha(root / "predictions.npz"),
            methods=c["methods"],
            rows=len(rows),
            numeric_targets_requested=False,
            training_fits=0,
        ),
    )
    print(
        json.dumps(dict(stage="PREDICTIONS_FROZEN", rows=len(rows), methods=len(predictions))),
        flush=True,
    )


def assess():
    from minimol.megascale_training import components, summarize

    c = checked_config()
    root = Path(c["out"])
    proof = prediction_proof(root)
    inputs = json.loads((root / "input_lock.json").read_text())
    rows = inputs["rows"]
    if set(proof["methods"]) != set(c["methods"]) or proof["rows"] != len(rows):
        raise ValueError("TEST prediction contract differs")
    write(
        root / "assessment_started.json",
        dict(
            state="NEW_TEST_LABEL_ACCESS_ATTEMPT_CONSUMED",
            protocol_sha256=sha(CONFIG),
            prediction_lock_sha256=sha(root / "prediction_lock.json"),
        ),
    )
    # Exact first input occurrence per(ref,mutant,sequence), same frozen dedup policy.
    needed = {(r["reference_id"], r["mutant"], r["variant"]) for r in rows}
    target = {}
    table = pq.read_table(
        c["raw_source"],
        columns=["WT_name", "mut_type", "aa_seq", "ddG_ML"],
        filters=[("WT_name", "in", inputs["assays"])],
    )
    for row in table.to_pylist():
        key = (row["WT_name"], row["mut_type"], row["aa_seq"])
        if key not in needed or key in target:
            continue
        try:
            value = float(row["ddG_ML"])
        except (ValueError, TypeError):
            value = float("nan")
        target[key] = value
    if set(target) != needed:
        raise ValueError("source TEST key mismatch; attempt remains consumed")
    y = np.array([target[(r["reference_id"], r["mutant"], r["variant"])] for r in rows])
    finite = np.isfinite(y)
    refs = np.array([r["reference_id"] for r in rows])
    counts = np.array([r["mutation_count"] for r in rows])
    np.save(root / "targets.npy", y)
    np.save(root / "finite_mask.npy", finite)
    lock = json.loads(Path(c["split_lock"]).read_text())
    mapping = components(lock)
    coverage = float(finite.mean())
    scored_refs = set(refs[finite])
    groups = {mapping[k] for k in scored_refs}
    qc = bool(
        coverage >= c["minimum_finite_coverage"]
        and scored_refs == set(inputs["assays"])
        and len(groups) == 8
        and all(
            int(((refs == key) & finite).sum()) >= c["minimum_rows_per_reference"]
            for key in scored_refs
        )
    )
    reports = {}
    paired = {}
    by_count = {}
    gate = False
    best = None
    if qc:
        with np.load(root / "predictions.npz", allow_pickle=False) as z:
            reports = {
                name: summarize(y[finite], z[name][finite], refs[finite], mapping)
                for name in c["methods"]
            }
            for count in sorted(set(counts[finite])):
                keep = finite & (counts == count)
                by_count[str(count)] = {
                    name: summarize(y[keep], z[name][keep], refs[keep], mapping)
                    for name in c["methods"]
                }
        candidate = reports["candidate"]
        best = min(
            ["ridge", "extra_trees"], key=lambda name: (reports[name]["component_macro_mae"], name)
        )
        baseline = reports[best]
        gate = bool(
            candidate["component_macro_mae"] < baseline["component_macro_mae"]
            and candidate["component_macro_spearman"]
            >= baseline["component_macro_spearman"] - c["rho_tolerance"]
            and candidate["reference"]["macro_mae"]
            <= baseline["reference"]["macro_mae"] * c["reference_mae_guard"]
        )
        for name in ["ridge", "extra_trees", "additive_mean"]:
            base = reports[name]["per_component"]
            values = candidate["per_component"]
            delta = np.array([values[k]["mae"] - base[k]["mae"] for k in sorted(values)])
            rng = np.random.default_rng(c["bootstrap_seed"])
            boot = delta[rng.integers(len(delta), size=(c["bootstrap_draws"], len(delta)))].mean(
                axis=1
            )
            paired[name] = dict(
                component_mae_delta=float(delta.mean()),
                components_better_mae=int((delta < 0).sum()),
                components=len(delta),
                descriptive_component_bootstrap_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
                reference_mae_delta=candidate["reference"]["macro_mae"]
                - reports[name]["reference"]["macro_mae"],
                references_better_mae=sum(
                    v["mae"] < reports[name]["reference"]["per_assay"][k]["mae"]
                    for k, v in candidate["reference"]["per_assay"].items()
                ),
            )
    write(
        root / "assessment.json",
        dict(
            schema="minimol_megascale_new_test_v1",
            qc_passed=qc,
            finite_coverage=coverage,
            input_rows=len(rows),
            scored_rows=int(finite.sum()),
            scored_references=len(scored_refs),
            scored_components=len(groups),
            reports=reports,
            paired=paired,
            by_mutation_count=by_count,
            strongest_mae_control=best,
            observed_primary_gate_passed=gate,
            test_assessed=True,
            new_test_now_consumed=True,
            training_fits=0,
            protocol_sha256=sha(CONFIG),
            prediction_lock_sha256=sha(root / "prediction_lock.json"),
            release_promoted=False,
            scope="Same-study publicdata, publisher-cluster/edit-screened references; not proven family/lab independence. CI descriptive, not formal noninferiority. Prior validation motivated recipe.",
        ),
    )
    write(
        root / "completion.json",
        dict(status="NEW_TEST_ASSESSED_COHORT_CONSUMED" if qc else "NEW_TEST_CONSUMED_QC_FAILED"),
    )
    write(
        root / "manifest.json", dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    )
    print(
        json.dumps(
            dict(
                qc=qc,
                gate=gate,
                metrics={
                    name: (v["component_macro_mae"], v["component_macro_spearman"])
                    for name, v in reports.items()
                },
            )
        ),
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "assess"])
    args = parser.parse_args(argv)
    predict() if args.stage == "predict" else assess()


if __name__ == "__main__":
    main()
