"""Validation-only matched own-pretrained50nt transfer recipe summary."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol import research_rna_pretrained as models
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_rna_masked_eval import cluster_delta
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def compute(config):
    c = read_json(config)
    if c.get("schema") != "minimol_rna_transfer_recipe_collection_v1":
        raise ValueError("transfer recipe collection required")
    pin = c["protocol"]
    proto_path = workspace_path(pin["path"], "configs")
    if sha256_file(proto_path) != pin["sha256"]:
        raise ValueError("transfer protocol changed")
    p = read_json(proto_path)
    if (
        p["identity"] != digest({k: v for k, v in p.items() if k != "identity"})
        or p["heldout_scoring"]
        or p["human_fit"]
    ):
        raise ValueError("transfer protocol/scope changed")
    if set(c["models"]) != {"gated63k", "reference"}:
        raise ValueError("both transfer families required")
    seeds = (
        [11, 29, 47] if c["phase"] == "confirmation" else [11] if c["phase"] == "screen" else None
    )
    if seeds is None:
        raise ValueError("explicit transfer phase required")
    frames = {key: [] for key in c["models"]}
    stats0 = None
    statistics = {}
    paths = {key: [] for key in c["models"]}
    data = workspace_path(p["data"], "artifacts")
    models.checked_data(data)
    if sha256_file(data / "report.json") != p["target_data_report_sha256"]:
        raise ValueError("transfer target data changed")
    v = pd.read_parquet(data / "validation.parquet")
    for family, items in c["models"].items():
        if set(items) != set(map(str, seeds)):
            raise ValueError("fixed phase seed matrix required")
        metrics = []
        for seed in seeds:
            item = items[str(seed)]
            path = workspace_path(item["path"], "artifacts")
            if sha256_file(path / "report.json") != item["sha256"]:
                raise ValueError("transfer model report changed")
            _, stats, r = models.runtime(path)
            if (
                r["family"] != family
                or r["seed"] != seed
                or r["completed_epochs"] != 90
                or r["batch"] != 1024
                or r["data_report_sha256"] != p["target_data_report_sha256"]
            ):
                raise ValueError("matched completed transfer model required")
            job = next(j for j in p["jobs"] if j["family"] == family and j["seed"] == seed)
            if sha256_file(job["config"]) != job["sha256"]:
                raise ValueError("transfer config changed")
            expected = models.Experiment.model_validate(read_json(job["config"])).model_dump()
            if digest(expected) != digest(read_json(path / "experiment.json")):
                raise ValueError("transfer experiment mismatch")
            _, source = models.load_source(
                expected["source"], expected["source_report_sha256"], seed, family
            )
            if source["data_report_sha256"] != p["source_data_report_sha256"]:
                raise ValueError("matched pretraining dataset required")
            if stats0 is not None and stats != stats0:
                raise ValueError("matched TRAIN scalers required")
            stats0 = stats
            f = pd.read_parquet(path / "validation_predictions.parquet")
            if f.record_id.tolist() != v.record_id.tolist() or not np.array_equal(
                f.target, v.value
            ):
                raise ValueError("transfer validation alignment changed")
            frames[family].append(f)
            metrics.append(
                models.metrics_runtime.metrics(
                    f.target.to_numpy(float), f.prediction.to_numpy(float)
                )
            )
            paths[family].append(dict(path=str(path), report_sha256=item["sha256"]))
        statistics[family] = dict(
            parameters=62753 if family == "gated63k" else 714681,
            per_seed=dict(zip(map(str, seeds), metrics, strict=True)),
            mean_mae=float(np.mean([m["mae"] for m in metrics])),
            sample_std_mae=float(np.std([m["mae"] for m in metrics], ddof=1))
            if len(seeds) > 1
            else None,
        )
    errors = {
        key: np.mean([abs(f.target - f.prediction).to_numpy(float) for f in items], axis=0)
        for key, items in frames.items()
    }
    paired = cluster_delta(errors["gated63k"] - errors["reference"], v.group_id.to_numpy())
    paired["scope"] = (
        "conditional on two frozen models;derived suffixgroups,not genes"
        if c["phase"] == "screen"
        else "conditional on six frozen models;derived suffixgroups,not genes"
    )
    gate = (
        statistics["gated63k"]["per_seed"]["11"]["mae"]
        < statistics["reference"]["per_seed"]["11"]["mae"]
    )
    if c["phase"] == "confirmation" and not gate:
        raise ValueError("predeclared seed11 confirmation gate not passed")
    gain = 1 - statistics["gated63k"]["mean_mae"] / statistics["reference"]["mean_mae"]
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
        schema="minimol_rna_transfer_recipe_summary_v1",
        phase=c["phase"],
        seeds=seeds,
        rows=len(v),
        statistics=statistics,
        models=paths,
        ranges=ranges,
        seed11_gate_passed=gate,
        relative_mean_mae_gain=gain,
        paired_mean_seed_error=paired,
        development_win=gain > 0 and paired["ci95"][1] < 0,
        all_seed_pairs_lower_mae=all(
            a["mae"] < b["mae"]
            for a, b in zip(
                statistics["gated63k"]["per_seed"].values(),
                statistics["reference"]["per_seed"].values(),
                strict=True,
            )
        ),
        protocol_sha256=pin["sha256"],
        collection=str(Path(config).resolve()),
        collection_sha256=sha256_file(config),
        code_sha256=sha256_file(__file__),
        runtime_sha256=sha256_file(models.__file__),
        heldout_labels_parsed_this_stage=False,
        human_labels_parsed_this_stage=False,
        prior_test_already_viewed=True,
        conditional_on_seed11_gate=True,
        best_seed_selected=False,
        ensemble=False,
        publication=False,
        scope="exploratory previouslyselecteddevelopment,not freshblind/SOTA;sourcepretraineddata samebothfamilies",
    )


def summarize(config, out):
    r = compute(config)
    out = cache_destination(out, "artifacts")
    write_json(out / "report.json", r)
    write_json(
        out / "series_card.json",
        dict(
            schema="minimol_rna_transfer_recipe_evidence_v1",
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
        raise ValueError("transfer summary changed")
    if read_json(root / "series_card.json")["report"] != r:
        raise ValueError("transfer evidence changed")
    checks = [models.verify(item["path"]) for items in r["models"].values() for item in items]
    return dict(
        status="VERIFIED_PRETRAINED_TRANSFER_RECIPE",
        models=len(checks),
        rows=r["rows"],
        development_win=r["development_win"],
        max_prediction_difference=max(x["max_prediction_difference"] for x in checks),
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
        p.exit(2, f"rna-transfer-recipe: {error}\n")


if __name__ == "__main__":
    main()
