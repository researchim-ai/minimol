"""Locked six-model evaluation for the new variable-length RNA task; no fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol import research_rna_masked as models
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]
METRICS = ["mae", "rmse", "spearman", "pearson_r2", "coefficient_of_determination"]


def checked_models(lock):
    root, _ = models.checked_data(lock["data"])
    if sha256_file(root / "report.json") != lock["data_report_sha256"]:
        raise ValueError("locked evaluation data changed")
    loaded = []
    if len(lock["models"]) != 6:
        raise ValueError("six predeclared single models required")
    seen = set()
    stats0 = None
    for item in lock["models"]:
        path = workspace_path(item["path"], "artifacts")
        if sha256_file(path / "report.json") != item["report_sha256"]:
            raise ValueError("frozen model report changed")
        model, stats, r = models.runtime(path)
        key = r["family"], r["seed"]
        if (
            key in seen
            or key != (item["family"], item["seed"])
            or r["completed_epochs"] != 30
            or r["epochs"] != 30
            or r["data_report_sha256"] != lock["data_report_sha256"]
            or Path(r["data"]) != root
            or r["batch"] != lock["batch"]
            or digest(read_json(path / "experiment.json")) != item["experiment_identity"]
        ):
            raise ValueError("matched completed experiment matrix required")
        if stats0 is not None and stats != stats0:
            raise ValueError("matched TRAIN-only scalers required")
        stats0 = stats
        seen.add(key)
        loaded.append((item, model, stats))
    if seen != {(f, s) for f in models.FAMILIES for s in SEEDS}:
        raise ValueError("exact family/seed matrix required")
    return root, loaded


def freeze(config, out):
    collection = read_json(config)
    if collection.get("schema") != "minimol_rna_masked_collection_v1":
        raise ValueError("masked collection required")
    protocol = read_json(collection["protocol"])
    if (
        protocol.get("identity") != digest({k: v for k, v in protocol.items() if k != "identity"})
        or protocol["schema"] != "minimol_rna_masked_protocol_v1"
        or protocol["runtime_sha256"] != sha256_file(models.__file__)
        or protocol["seeds"] != SEEDS
        or len(protocol["jobs"]) != 6
        or any(
            protocol[k] is not False
            for k in ["target_fit", "target_calibration", "ensemble", "best_seed_selected"]
        )
    ):
        raise ValueError("predeclared masked protocol changed")
    rows = []
    for job in protocol["jobs"]:
        path = collection["models"][job["family"]][str(job["seed"])]
        if sha256_file(job["config"]) != job["config_sha256"]:
            raise ValueError("predeclared experiment changed")
        rows.append(
            dict(
                path=path,
                family=job["family"],
                seed=job["seed"],
                report_sha256=sha256_file(Path(path) / "report.json"),
                experiment_identity=digest(
                    models.Experiment.model_validate(read_json(job["config"])).model_dump()
                ),
            )
        )
    lock = dict(
        schema="minimol_rna_masked_eval_lock_v1",
        data=protocol["data"],
        data_report_sha256=protocol["data_report_sha256"],
        models=rows,
        batch=protocol["batch"],
        protocol_sha256=sha256_file(collection["protocol"]),
        code_sha256=sha256_file(__file__),
        runtime_sha256=sha256_file(models.__file__),
        target_fit=False,
        target_calibration=False,
        ensemble=False,
        best_seed_selected=False,
        test_labels_read=False,
        human_labels_read=False,
        publication=False,
    )
    checked_models(lock)
    out = cache_destination(out, "artifacts")
    lock["identity"] = digest(lock)
    write_json(out / "lock.json", lock)
    return lock


def checked_lock(run):
    root = workspace_path(run, "artifacts")
    lock = read_json(root / "lock.json")
    if (
        lock.get("schema") != "minimol_rna_masked_eval_lock_v1"
        or lock["identity"] != digest({k: v for k, v in lock.items() if k != "identity"})
        or lock["code_sha256"] != sha256_file(__file__)
        or lock["runtime_sha256"] != sha256_file(models.__file__)
    ):
        raise ValueError("evaluation lock/runtime changed")
    return lock


def cluster_delta(delta, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(1000):
        sample = rng.integers(0, len(unique), len(unique))
        draws.append(float(sums[sample].sum() / counts[sample].sum()))
    return dict(
        candidate_minus_reference=float(np.mean(delta)),
        ci95=[float(v) for v in np.quantile(draws, [0.025, 0.975])],
        groups=len(unique),
        draws=1000,
        seed=11,
        scope="conditional on six frozen models;derived suffix25 components,not genes",
    )


def summary(part):
    families = {}
    for family in models.FAMILIES:
        per_seed = {}
        for seed in SEEDS:
            per_seed[str(seed)] = (
                models.metrics_runtime.metrics(
                    part.value.to_numpy(float), part[f"{family}_{seed}"].to_numpy(float)
                )
                if len(part)
                else dict.fromkeys(METRICS)
            )
        families[family] = dict(
            per_seed=per_seed,
            mean_mae=float(np.mean([m["mae"] for m in per_seed.values()])) if len(part) else None,
            sample_std_mae=float(np.std([m["mae"] for m in per_seed.values()], ddof=1))
            if len(part)
            else None,
        )
    reference = families["masked_optimus"]["mean_mae"]
    return dict(
        rows=len(part),
        groups=part.group_id.nunique(),
        families=families,
        relative_mean_mae_gain=(1 - families["masked_gated"]["mean_mae"] / reference)
        if reference
        else None,
    )


def summarize(frame):
    result = {}
    for name in ["random_test", "human_transfer"]:
        part = frame[frame.cohort_name.eq(name)]
        item = summary(part)
        item["per_length"] = {str(n): summary(part[part.length.eq(n)]) for n in range(25, 101)}
        item["ranges"] = {
            f"{a}-{b}": summary(part[part.length.between(a, b)])
            for a, b in [(25, 44), (45, 64), (65, 84), (85, 100)]
        }
        if len(part):
            errors = {
                f: np.mean(
                    [
                        abs(part.value.to_numpy(float) - part[f"{f}_{s}"].to_numpy(float))
                        for s in SEEDS
                    ],
                    axis=0,
                )
                for f in models.FAMILIES
            }
            item["paired_mean_seed_error"] = cluster_delta(
                errors["masked_gated"] - errors["masked_optimus"], part.group_id.to_numpy()
            )
        result[name] = item
    return result


def predictions(lock):
    models.setup("cpu")
    root, loaded = checked_models(lock)
    parts = []
    for prefix, name in [("test", "random_test"), ("human_transfer", "human_transfer")]:
        inputs = pd.read_parquet(root / f"{prefix}_inputs.parquet")
        part = inputs.copy()
        part["cohort_name"] = name
        if len(inputs):
            x, mask = models.tensors(inputs.sequence, "cpu")
            for item, model, stats in loaded:
                part[f"{item['family']}_{item['seed']}"] = models.outputs(model, x, mask, stats)
        parts.append(part)
    # No heldout target table is opened until ALL prediction arrays exist.
    scored = []
    for part, prefix in zip(parts, ["test", "human_transfer"], strict=True):
        labels = pd.read_parquet(root / f"{prefix}_labels.parquet")
        if part.record_id.tolist() != labels.record_id.tolist():
            raise ValueError("evaluation label alignment changed")
        part["value"] = labels.value.to_numpy(float)
        scored.append(part)
    return pd.concat(scored, ignore_index=True)


def evaluate(run, out):
    lock = checked_lock(run)
    out = cache_destination(out, "artifacts")
    frame = predictions(lock)
    metrics = summarize(frame)
    primary = metrics["random_test"]
    passed = (
        primary["relative_mean_mae_gain"] is not None
        and primary["relative_mean_mae_gain"] >= 0.02
        and primary["paired_mean_seed_error"]["ci95"][1] < 0
    )
    out.mkdir(parents=True)
    frame.to_parquet(out / "predictions.parquet", index=False)
    report = dict(
        schema="minimol_rna_masked_evaluation_v1",
        lock=str(workspace_path(run, "artifacts")),
        lock_sha256=sha256_file(workspace_path(run, "artifacts") / "lock.json"),
        code_sha256=sha256_file(__file__),
        runtime_sha256=sha256_file(models.__file__),
        cohorts=metrics,
        primary="random_test",
        primary_criterion_passed=passed,
        target_fit=False,
        target_calibration=False,
        ensemble=False,
        best_seed_selected=False,
        independent_laboratory=False,
        official_author_benchmark=False,
        publication=False,
        files={"predictions.parquet": sha256_file(out / "predictions.parquet")},
    )
    write_json(out / "report.json", report)
    return report


def verify(run):
    root = workspace_path(run, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_rna_masked_evaluation_v1"
        or report["code_sha256"] != sha256_file(__file__)
        or report["runtime_sha256"] != sha256_file(models.__file__)
        or any(
            report[k] is not False
            for k in [
                "target_fit",
                "target_calibration",
                "ensemble",
                "best_seed_selected",
                "publication",
            ]
        )
    ):
        raise ValueError("evaluation runtime/scope changed")
    lock = checked_lock(report["lock"])
    if sha256_file(Path(report["lock"]) / "lock.json") != report["lock_sha256"]:
        raise ValueError("evaluation lock changed")
    if report["files"] != {"predictions.parquet": sha256_file(root / "predictions.parquet")}:
        raise ValueError("evaluation predictions changed")
    frame = pd.read_parquet(root / "predictions.parquet")
    pd.testing.assert_frame_equal(frame, predictions(lock), check_exact=True)
    metrics = summarize(frame)
    p = metrics["random_test"]
    passed = (
        p["relative_mean_mae_gain"] is not None
        and p["relative_mean_mae_gain"] >= 0.02
        and p["paired_mean_seed_error"]["ci95"][1] < 0
    )
    if report["cohorts"] != metrics or report["primary_criterion_passed"] != passed:
        raise ValueError("evaluation aggregates changed")
    return dict(
        status="VERIFIED_MASKED_SIX_MODEL_BENCHMARK",
        rows=len(frame),
        models=6,
        primary_criterion_passed=passed,
        target_fit=False,
        target_calibration=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["freeze", "evaluate", "verify"]:
        p = sub.add_parser(name)
        p.add_argument("config" if name == "freeze" else "run")
        if name != "verify":
            p.add_argument("--out", required=True)
    a = parser.parse_args(argv)
    try:
        r = (
            freeze(a.config, a.out)
            if a.command == "freeze"
            else evaluate(a.run, a.out)
            if a.command == "evaluate"
            else verify(a.run)
        )
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"rna-masked-eval: {error}\n")


if __name__ == "__main__":
    main()
