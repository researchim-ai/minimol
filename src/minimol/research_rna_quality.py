"""Predeclared90epoch validation matrix;no new heldout/human label parsing."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol import research_rna_convergence as continuation
from minimol import research_rna_grouped as grouped
from minimol import research_rna_masked as masked
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_rna_masked_eval import cluster_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

FAMILIES = ["fixed16", "projected16", "reference", "grouped16"]
SEEDS = [11, 29, 47]


def dependencies():
    return dict(
        continuation=sha256_file(continuation.__file__),
        grouped=sha256_file(grouped.__file__),
        paired=sha256_file(Path(masked.__file__).with_name("research_rna_masked_eval.py")),
    )


def compute(config):
    c = read_json(config)
    if c.get("schema") != "minimol_rna_quality_collection_v1" or set(c["models"]) != set(FAMILIES):
        raise ValueError("fixed4family quality matrix required")
    protocols = {}
    for key in ["convergence_protocol", "grouped_protocol"]:
        pin = c[key]
        path = workspace_path(pin["path"], "configs")
        if sha256_file(path) != pin["sha256"]:
            raise ValueError("predeclared protocol changed")
        p = read_json(path)
        if (
            p["identity"] != digest({k: v for k, v in p.items() if k != "identity"})
            or p["heldout_scoring"]
            or p["human_fit"]
        ):
            raise ValueError("protocol scope changed")
        protocols[key] = p
    cp, gp = protocols["convergence_protocol"], protocols["grouped_protocol"]
    if cp["data_report_sha256"] != gp["data_report_sha256"] or (
        cp["epochs"] != 90 or gp["epochs"] != 90
    ):
        raise ValueError("matched dataset/epochs required")
    frames = {key: [] for key in FAMILIES}
    reports = {key: [] for key in FAMILIES}
    scalers = []
    paths = {key: [] for key in FAMILIES}
    data = None
    for family in FAMILIES:
        if set(c["models"][family]) != set(map(str, SEEDS)):
            raise ValueError("exact three-seed matrix required")
        for seed in SEEDS:
            pin = c["models"][family][str(seed)]
            path = workspace_path(pin["path"], "artifacts")
            if sha256_file(path / "report.json") != pin["sha256"]:
                raise ValueError("quality model report changed")
            module = grouped if family == "grouped16" else continuation
            _, stats, r = module.runtime(path)
            if (
                r["family"] != family
                or r["seed"] != seed
                or r["completed_epochs"] != 90
                or r["epochs"] != 90
                or r["batch"] != 1024
                or r["data_report_sha256"] != cp["data_report_sha256"]
            ):
                raise ValueError("complete matched90epoch models required")
            protocol = gp if family == "grouped16" else cp
            job = next(
                j
                for j in protocol["jobs"]
                if j["seed"] == seed and (family == "grouped16" or j["family"] == family)
            )
            cfg = workspace_path(job["config"], "configs")
            expected_sha = job.get("config_sha256", job.get("sha256"))
            if sha256_file(cfg) != expected_sha:
                raise ValueError("predeclared training config changed")
            expected = module.Experiment.model_validate(read_json(cfg)).model_dump()
            if digest(expected) != digest(read_json(path / "experiment.json")):
                raise ValueError("quality experiment mismatch")
            if data is None:
                data = workspace_path(r["data"], "artifacts")
            if workspace_path(r["data"], "artifacts") != data:
                raise ValueError("same data required")
            frames[family].append(pd.read_parquet(path / "validation_predictions.parquet"))
            reports[family].append(r)
            scalers.append(stats)
            paths[family].append(dict(path=str(path), report_sha256=pin["sha256"]))
    masked.checked_data(data)
    if sha256_file(data / "report.json") != cp["data_report_sha256"] or any(
        s != scalers[0] for s in scalers
    ):
        raise ValueError("TRAIN scaler/data mismatch")
    v = pd.read_parquet(data / "validation.parquet")
    statistics = {}
    errors = {}
    for family, items in frames.items():
        for p in items:
            if p.record_id.tolist() != v.record_id.tolist() or not np.array_equal(
                p.target, v.value
            ):
                raise ValueError("matched validation alignment required")
        metrics = [
            masked.metrics_runtime.metrics(p.target.to_numpy(float), p.prediction.to_numpy(float))
            for p in items
        ]
        statistics[family] = dict(
            parameters=reports[family][0]["parameters"],
            per_seed=dict(zip(map(str, SEEDS), metrics, strict=True)),
            mean_mae=float(np.mean([m["mae"] for m in metrics])),
            sample_std_mae=float(np.std([m["mae"] for m in metrics], ddof=1)),
            best_epochs=[r["best_epoch"] for r in reports[family]],
        )
        errors[family] = np.mean(
            [abs(p.target - p.prediction).to_numpy(float) for p in items], axis=0
        )
    paired = cluster_delta(errors["grouped16"] - errors["reference"], v.group_id.to_numpy())
    normpaired = cluster_delta(errors["grouped16"] - errors["projected16"], v.group_id.to_numpy())
    gain = 1 - statistics["grouped16"]["mean_mae"] / statistics["reference"]["mean_mae"]
    ranges = {}
    for lo, hi in [(25, 44), (45, 64), (65, 84), (85, 100)]:
        keep = v.length.between(lo, hi).to_numpy()
        ranges[f"{lo}-{hi}"] = dict(
            rows=int(keep.sum()),
            mean_mae={
                key: float(e[keep].mean()) if keep.any() else None for key, e in errors.items()
            },
        )
    return dict(
        schema="minimol_rna_quality_summary_v1",
        rows=len(v),
        statistics=statistics,
        models=paths,
        ranges=ranges,
        relative_mean_mae_gain=gain,
        paired_mean_seed_error=paired,
        normalization_comparison=normpaired,
        all_seed_pairs_lower_mae=all(
            a["mae"] < b["mae"]
            for a, b in zip(
                statistics["grouped16"]["per_seed"].values(),
                statistics["reference"]["per_seed"].values(),
                strict=True,
            )
        ),
        development_win=gain > 0 and paired["ci95"][1] < 0,
        collection=str(Path(config).resolve()),
        collection_sha256=sha256_file(config),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        heldout_labels_parsed_this_stage=False,
        human_labels_parsed_this_stage=False,
        prior_test_already_viewed=True,
        target_calibration=False,
        ensemble=False,
        best_seed_selected=False,
        publication=False,
        scope="previouslyselected development,not freshblind/SOTA;derived suffixgroups,not genes",
    )


def summarize(config, out):
    r = compute(config)
    out = cache_destination(out, "artifacts")
    write_json(out / "report.json", r)
    write_json(
        out / "series_card.json",
        dict(
            schema="minimol_rna_quality_evidence_v1",
            report=r,
            default_seed=11,
            weights_released=False,
        ),
    )
    return r


def verify(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if compute(r["collection"]) != r:
        raise ValueError("quality summary changed")
    if read_json(root / "series_card.json")["report"] != r:
        raise ValueError("quality evidence changed")
    checks = {}
    for family, items in r["models"].items():
        module = grouped if family == "grouped16" else continuation
        checks[family] = [module.verify(item["path"]) for item in items]
    return dict(
        status="VERIFIED90EPOCH_QUALITY_MATRIX",
        models=12,
        rows=r["rows"],
        development_win=r["development_win"],
        max_prediction_difference=max(
            x["max_prediction_difference"] for items in checks.values() for x in items
        ),
        heldout_labels_parsed=False,
        human_labels_parsed=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("summarize")
    t.add_argument("config")
    t.add_argument("--out", required=True)
    t = sub.add_parser("verify")
    t.add_argument("run")
    a = p.parse_args(argv)
    try:
        r = summarize(a.config, a.out) if a.command == "summarize" else verify(a.run)
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"rna-quality: {error}\n")


if __name__ == "__main__":
    main()
