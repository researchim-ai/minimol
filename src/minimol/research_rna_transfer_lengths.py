"""Deterministic per-length supplement from frozen reassessment predictions;no model changes."""

import argparse
import json

import pandas as pd

from minimol import research_rna_masked as masked
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def length_metrics(frame):
    columns = [f"{f}_{s}" for f in ["gated63k", "reference"] for s in [11, 29, 47]] + [
        "gated63k_ensemble",
        "reference_ensemble",
    ]
    keys = ["mae", "rmse", "spearman", "pearson_r2", "coefficient_of_determination"]
    result = {}
    for cohort in ["random_test", "human_transfer"]:
        part = frame[frame.cohort_name.eq(cohort)]
        rows = {}
        for n in range(25, 101):
            p = part[part.length.eq(n)]
            rows[str(n)] = dict(
                rows=len(p),
                groups=p.group_id.nunique(),
                metrics={
                    c: masked.metrics_runtime.metrics(p.value.to_numpy(float), p[c].to_numpy(float))
                    if len(p)
                    else dict.fromkeys(keys)
                    for c in columns
                },
            )
        result[cohort] = dict(
            rows=len(part),
            covered_lengths=sum(v["rows"] > 0 for v in rows.values()),
            missing_lengths=[int(n) for n, v in rows.items() if not v["rows"]],
            per_length=rows,
        )
    return result


def compute(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if r["schema"] != "minimol_rna_transfer_assessment_v1" or r["files"] != {
        "predictions.parquet": sha256_file(root / "predictions.parquet")
    }:
        raise ValueError("frozen assessment predictions changed")
    return dict(
        schema="minimol_rna_transfer_lengths_v1",
        assessment=str(root),
        assessment_report_sha256=sha256_file(root / "report.json"),
        predictions_sha256=r["files"]["predictions.parquet"],
        cohorts=length_metrics(pd.read_parquet(root / "predictions.parquet")),
        code_sha256=sha256_file(__file__),
        metrics_runtime_sha256=sha256_file(masked.metrics_runtime.__file__),
        prior_test_already_viewed=True,
        model_predictions_regenerated=False,
        model_selection=False,
    )


def report(run, out):
    r = compute(run)
    out = cache_destination(out, "artifacts")
    write_json(out / "report.json", r)
    return r


def verify(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if compute(r["assessment"]) != r:
        raise ValueError("per-length supplement changed")
    return dict(
        status="VERIFIED_PER_LENGTH_SUPPLEMENT",
        rows=sum(c["rows"] for c in r["cohorts"].values()),
        model_predictions_regenerated=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("report")
    t.add_argument("run")
    t.add_argument("--out", required=True)
    t = sub.add_parser("verify")
    t.add_argument("run")
    a = p.parse_args(argv)
    try:
        r = report(a.run, a.out) if a.command == "report" else verify(a.run)
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"rna-transfer-lengths: {error}\n")


if __name__ == "__main__":
    main()
