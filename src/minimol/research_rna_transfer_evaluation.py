"""One locked reassessment of the previously viewed variableRNA benchmark,no selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol import research_rna_compact_ensemble as serving
from minimol import research_rna_transfer_recipe as recipe
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_rna_masked_eval import cluster_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

FAMILIES = ["gated63k", "reference"]
SEEDS = [11, 29, 47]


def dependencies():
    return dict(
        serving=sha256_file(serving.__file__),
        recipe=sha256_file(recipe.__file__),
        runtime=sha256_file(serving.models.__file__),
    )


def freeze(config, plan, out):
    r = recipe.compute(config)
    if r["phase"] != "confirmation" or not r["seed11_gate_passed"]:
        raise ValueError("completed transfer confirmation required")
    p = read_json(plan)
    if (
        p["identity"] != digest({k: v for k, v in p.items() if k != "identity"})
        or p["weights"] != [1 / 3] * 3
    ):
        raise ValueError("fixed ensemble plan required")
    proto = read_json(read_json(config)["protocol"]["path"])
    lock = dict(
        schema="minimol_rna_transfer_assessment_lock_v1",
        models=r["models"],
        data=proto["data"],
        data_report_sha256=proto["target_data_report_sha256"],
        collection_sha256=sha256_file(config),
        ensemble_plan_sha256=sha256_file(plan),
        prior_test_already_viewed=True,
        selection_on_reassessment=False,
        primary="ownfixedensemble versus fixedreference11MAE;report singles and referenceensemble too",
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        publication=False,
    )
    lock["identity"] = digest(lock)
    out = cache_destination(out, "artifacts")
    write_json(out / "lock.json", lock)
    return lock


def checked_lock(run):
    lock = read_json(workspace_path(run, "artifacts") / "lock.json")
    if (
        lock["schema"] != "minimol_rna_transfer_assessment_lock_v1"
        or lock["identity"] != digest({k: v for k, v in lock.items() if k != "identity"})
        or lock["code_sha256"] != sha256_file(__file__)
        or lock["dependencies"] != dependencies()
    ):
        raise ValueError("reassessment lock/runtime changed")
    root, _ = serving.models.checked_data(lock["data"])
    if sha256_file(root / "report.json") != lock["data_report_sha256"]:
        raise ValueError("reassessment data changed")
    loaded = {}
    for family in FAMILIES:
        members = lock["models"][family]
        if len(members) != 3:
            raise ValueError("fixed3seed assessment required")
        loaded[family] = [serving.load_member(item) for item in members]
        for (model, stats, r), seed in zip(loaded[family], SEEDS, strict=True):
            if (
                r["seed"] != seed
                or r["family"] != family
                or r["data_report_sha256"] != lock["data_report_sha256"]
            ):
                raise ValueError("assessment member/seed/data mismatch")
    return root, loaded


def predictions(run):
    serving.models.setup("cpu")
    root, loaded = checked_lock(run)
    parts = []
    for prefix, name in [("test", "random_test"), ("human_transfer", "human_transfer")]:
        p = pd.read_parquet(root / f"{prefix}_inputs.parquet")
        x, m = serving.models.tensors(p.sequence, "cpu")
        p = p.copy()
        p["cohort_name"] = name
        for family in FAMILIES:
            for (model, stats, _), seed in zip(loaded[family], SEEDS, strict=True):
                p[f"{family}_{seed}"] = serving.models.outputs(model, x, m, stats)
            p[f"{family}_ensemble"] = p[[f"{family}_{s}" for s in SEEDS]].mean(axis=1)
        parts.append(p)
    # All predictions,including both frozen mixtures,before opening any target table.
    scored = []
    for p, prefix in zip(parts, ["test", "human_transfer"], strict=True):
        labels = pd.read_parquet(root / f"{prefix}_labels.parquet")
        if p.record_id.tolist() != labels.record_id.tolist():
            raise ValueError("assessment label alignment changed")
        p["value"] = labels.value.to_numpy(float)
        scored.append(p)
    return pd.concat(scored, ignore_index=True)


def summary(frame):
    result = {}
    for name, p in frame.groupby("cohort_name"):
        metrics = {
            key: serving.models.metrics_runtime.metrics(
                p.value.to_numpy(float), p[key].to_numpy(float)
            )
            for key in [
                *[f"{f}_{s}" for f in FAMILIES for s in SEEDS],
                *[f"{f}_ensemble" for f in FAMILIES],
            ]
        }
        err = {key: abs(p.value.to_numpy(float) - p[key].to_numpy(float)) for key in metrics}
        single = {f: float(np.mean([metrics[f"{f}_{s}"]["mae"] for s in SEEDS])) for f in FAMILIES}
        single_ci = cluster_delta(
            np.mean([err[f"gated63k_{s}"] for s in SEEDS], 0)
            - np.mean([err[f"reference_{s}"] for s in SEEDS], 0),
            p.group_id.to_numpy(),
        )
        default_ci = cluster_delta(
            err["gated63k_ensemble"] - err["reference_11"], p.group_id.to_numpy()
        )
        ensemble_ci = cluster_delta(
            err["gated63k_ensemble"] - err["reference_ensemble"], p.group_id.to_numpy()
        )
        ranges = {}
        for lo, hi in [(25, 44), (45, 64), (65, 84), (85, 100)]:
            keep = p.length.between(lo, hi).to_numpy()
            ranges[f"{lo}-{hi}"] = dict(
                rows=int(keep.sum()),
                mae={key: float(e[keep].mean()) if keep.any() else None for key, e in err.items()},
            )
        result[name] = dict(
            rows=len(p),
            groups=p.group_id.nunique(),
            metrics=metrics,
            mean_single_mae=single,
            mean_single_relative_gain=1 - single["gated63k"] / single["reference"],
            mean_single_ci=single_ci,
            ensemble_vs_default_reference_gain=1
            - metrics["gated63k_ensemble"]["mae"] / metrics["reference_11"]["mae"],
            ensemble_vs_default_reference_ci=default_ci,
            ensemble_vs_reference_ensemble_gain=1
            - metrics["gated63k_ensemble"]["mae"] / metrics["reference_ensemble"]["mae"],
            ensemble_vs_reference_ensemble_ci=ensemble_ci,
            own_single_deployment_parameters=62753,
            own_ensemble_deployment_parameters=188259,
            reference_single_parameters=714681,
            reference_ensemble_parameters=2144043,
            all_single_seed_pairs_lower_mae=all(
                metrics[f"gated63k_{s}"]["mae"] < metrics[f"reference_{s}"]["mae"] for s in SEEDS
            ),
            ranges=ranges,
            mean_single_win=single_ci["candidate_minus_reference"] < 0 and single_ci["ci95"][1] < 0,
            ensemble_win_vs_default_reference=default_ci["candidate_minus_reference"] < 0
            and default_ci["ci95"][1] < 0,
        )
    return result


def evaluate(run, out):
    frame = predictions(run)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    frame.to_parquet(out / "predictions.parquet", index=False)
    r = dict(
        schema="minimol_rna_transfer_assessment_v1",
        lock=str(workspace_path(run, "artifacts")),
        lock_sha256=sha256_file(workspace_path(run, "artifacts") / "lock.json"),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        cohorts=summary(frame),
        files={"predictions.parquet": sha256_file(out / "predictions.parquet")},
        prior_test_already_viewed=True,
        selection_on_reassessment=False,
        target_calibration=False,
        best_seed_selected=False,
        publication=False,
        scope="previouslyviewed fixedbenchmark reassessment,not freshblind/SOTA;no tuning after this assessment",
    )
    write_json(out / "report.json", r)
    return r


def verify(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
        or sha256_file(Path(r["lock"]) / "lock.json") != r["lock_sha256"]
    ):
        raise ValueError("assessment runtime/lock changed")
    if r["files"] != {"predictions.parquet": sha256_file(root / "predictions.parquet")}:
        raise ValueError("assessment predictions changed")
    saved = pd.read_parquet(root / "predictions.parquet")
    pd.testing.assert_frame_equal(saved, predictions(r["lock"]), check_exact=True)
    if summary(saved) != r["cohorts"]:
        raise ValueError("assessment metrics changed")
    return dict(
        status="VERIFIED_PREVIOUSLY_VIEWED_TRANSFER_BENCHMARK",
        rows=len(saved),
        single_models=6,
        ensembles=2,
        prior_test_already_viewed=True,
        selection_on_reassessment=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("freeze")
    t.add_argument("config")
    t.add_argument("--plan", required=True)
    t.add_argument("--out", required=True)
    t = sub.add_parser("evaluate")
    t.add_argument("run")
    t.add_argument("--out", required=True)
    t = sub.add_parser("verify")
    t.add_argument("run")
    a = p.parse_args(argv)
    try:
        r = (
            freeze(a.config, a.plan, a.out)
            if a.command == "freeze"
            else evaluate(a.run, a.out)
            if a.command == "evaluate"
            else verify(a.run)
        )
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"rna-transfer-assessment: {error}\n")


if __name__ == "__main__":
    main()
