"""Frozen fresh-model test:save predictions before decoding reserved outcomes once."""

import argparse

import numpy as np
import pandas as pd
import torch

from minimol import research_rna_castillo_fast as fast
from minimol import research_rna_castillo_models as models
from minimol import research_rna_castillo_train as train
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_rna_castillo_eval import interval
from minimol.research_rna_castillo_partition import role
from minimol.research_rna_castillo_source import verify as source_verify
from minimol.research_rna_castillo_train_verify import artifact
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]
FAMILIES = ["gated37k", "reference475k"]


def files(root, report):
    for name, digest in report["files"].items():
        if "/" in name or name.startswith(".") or sha256_file(root / name) != digest:
            raise ValueError("frozen assessment artifact changed")


def protocol(config):
    c = read_json(config)
    if (
        c["schema"] != "minimol_rna_castillo_fresh_test_protocol_v1"
        or c["primary_cohort"] != "n50"
        or c["bootstrap_draws"] != 1000
        or c["bootstrap_seed"] != 20261206
    ):
        raise ValueError("prospective fixed fresh-model test protocol required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen test dependency changed")
    if {(r["family"], r["seed"]) for r in c["models"]} != {
        (f, s) for f in FAMILIES for s in SEEDS
    } or len(c["models"]) != 6:
        raise ValueError("all six fixed models required")
    return c


def inputs(c):
    root = artifact(c["data"])
    r = read_json(root / "report.json")
    path = root / "future_test_inputs.parquet"
    if sha256_file(path) != r["files"][path.name]:
        raise ValueError("reserved inputs changed")
    f = pd.read_parquet(path)
    if len(f) != 22844 or not f.group_id.map(role).eq("future_test").all():
        raise ValueError("reserved future groups only")
    for split in ["train", "validation"]:
        p = root / f"{split}_inputs.parquet"
        if sha256_file(p) != r["files"][p.name]:
            raise ValueError("development inputs changed")
        if set(f.group_id) & set(pd.read_parquet(p).group_id):
            raise ValueError("future groups overlap development")
    return f


def predict(config, out):
    c = protocol(config)
    frame = inputs(c)
    models.setup("cpu")
    x, lengths = train.arrays(frame, "cpu")
    values = {}
    for row in c["models"]:
        root = artifact(row["run"])
        r = read_json(root / "report.json")
        files(root, r)
        required = (
            "COMPLETED_CONTINUATION" if row["family"] == "gated37k" else "COMPLETED_FRESH_TRAINING"
        )
        if (
            r["status"] != required
            or r["family"] != row["family"]
            or r["seed"] != row["seed"]
            or r["future_test_labels_read"]
        ):
            raise ValueError("fixed complete pre-test model required")
        net = fast.build(row["family"], row["seed"])
        net.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        state = read_json(root / "normalization.json")
        values[f"{row['family']}_{row['seed']}"] = train.predictions(net, x, lengths, state)
    for family in FAMILIES:
        values[family + "_ensemble"] = np.mean([values[f"{family}_{s}"] for s in SEEDS], axis=0)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    frame.to_parquet(out / "inputs.parquet", index=False)
    np.savez(out / "predictions.npz", record_id=frame.record_id.to_numpy(str), **values)
    result = dict(
        schema="minimol_rna_castillo_fresh_test_predictions_v1",
        status="ALL_PREDICTIONS_SAVED_BEFORE_TEST_TARGETS",
        rows=len(frame),
        future_test_labels_read=False,
        device="cpu",
        automatic_publication=False,
        files={p.name: sha256_file(p) for p in out.iterdir()},
    )
    write_json(out / "report.json", result)
    return result


def decode_reserved(raw, frame):
    """Numerically decode only already-selected reserved rows,not other study roles."""
    y = np.empty(len(frame), float)
    for cohort, file, field in [("n25", "Fig_S13.csv", "MRL_avg"), ("n50", "Fig_S14.csv", "MRL")]:
        ids = np.flatnonzero(frame.cohort.eq(cohort))
        f = frame.iloc[ids]
        text = pd.read_csv(
            raw / file, usecols=["UTR", field], dtype=str, keep_default_na=False
        ).iloc[f.source_row.to_numpy()]
        if not np.array_equal(text.UTR, f.sequence):
            raise ValueError("reserved target/sequence alignment mismatch")
        y[ids] = pd.to_numeric(text[field], errors="coerce").to_numpy(float)
    return y


def score(frame, values, y):
    if not np.isfinite(y).all():
        raise ValueError("all reserved labels must be finite;no opportunistic filtering")
    result = {}
    for cohort in ["n25", "n50"]:
        ids = frame.cohort.eq(cohort).to_numpy()
        yy = y[ids]
        m = {k: metrics(yy, v[ids]) for k, v in values.items()}
        ci = interval(
            yy,
            values["gated37k_ensemble"][ids],
            values["reference475k_ensemble"][ids],
            frame.group_id.to_numpy(str)[ids],
        )
        result[cohort] = dict(
            rows=len(yy),
            metrics=m,
            ensemble_mae_delta=ci,
            relative_mae_gain=1
            - m["gated37k_ensemble"]["mae"] / m["reference475k_ensemble"]["mae"],
            superiority_supported=ci["ci95"][1] < 0,
            all_seed_pairs_lower_mae=all(
                m[f"gated37k_{s}"]["mae"] < m[f"reference475k_{s}"]["mae"] for s in SEEDS
            ),
        )
    return result


def saved(root):
    r = read_json(root / "report.json")
    if (
        r["schema"] != "minimol_rna_castillo_fresh_test_predictions_v1"
        or r["status"] != "ALL_PREDICTIONS_SAVED_BEFORE_TEST_TARGETS"
        or r["future_test_labels_read"]
    ):
        raise ValueError("all predictions must have preceded test target decoding")
    files(root, r)
    c = protocol(root / "protocol.json")
    frame = pd.read_parquet(root / "inputs.parquet")
    expected = inputs(c)
    if not frame.equals(expected):
        raise ValueError("reserved saved input alignment mismatch")
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        if not np.array_equal(data["record_id"], frame.record_id.to_numpy(str)):
            raise ValueError("prediction alignment mismatch")
        values = {k: data[k].copy() for k in data.files if k != "record_id"}
    return c, frame, values


def assess(run, out):
    root = artifact(run)
    c, frame, values = saved(root)
    raw, _ = source_verify(c["source"])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    y = decode_reserved(raw, frame)
    results = score(frame, values, y)
    pd.DataFrame(dict(record_id=frame.record_id, value=y)).to_parquet(
        out / "labels.parquet", index=False
    )
    result = dict(
        schema="minimol_rna_castillo_fresh_test_assessment_v1",
        status="COMPLETED_FROZEN_RESERVED_TEST",
        prediction_run=str(root.relative_to(WORKSPACE)),
        prediction_report_sha256=sha256_file(root / "report.json"),
        primary_cohort="n50",
        primary="fixed3seedensemble_MAE_delta",
        results=results,
        primary_superiority_supported=results["n50"]["superiority_supported"],
        future_test_now_consumed=True,
        predictions_saved_before_targets=True,
        original_author_weights_benchmarked=False,
        independent_laboratory=False,
        comparison="own37k90epoch vs locally trained475k30epoch reference;not equal updates",
        automatic_publication=False,
        files={"labels.parquet": sha256_file(out / "labels.parquet")},
    )
    write_json(out / "report.json", result)
    return result


def verify(run, out):
    root = artifact(run)
    r = read_json(root / "report.json")
    if r["schema"] != "minimol_rna_castillo_fresh_test_assessment_v1":
        raise ValueError("completed frozen assessment required")
    files(root, r)
    prediction = artifact(r["prediction_run"])
    if sha256_file(prediction / "report.json") != r["prediction_report_sha256"]:
        raise ValueError("prediction report changed")
    _, frame, values = saved(prediction)
    labels = pd.read_parquet(root / "labels.parquet")
    if not np.array_equal(labels.record_id, frame.record_id):
        raise ValueError("cached test label alignment mismatch")
    if score(frame, values, labels.value.to_numpy(float)) != r["results"]:
        raise ValueError("test metrics/interval mismatch")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    result = dict(
        schema="minimol_rna_castillo_fresh_test_verified_v1",
        status="PASS_CACHED_TEST_RECOMPUTATION",
        assessment_report_sha256=sha256_file(root / "report.json"),
        raw_test_targets_reread=False,
        bootstrap_draws=1000,
        all_six_seeds_retained=True,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["predict", "assess", "verify"])
    p.add_argument("input")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    globals()[args.command](args.input, args.out)


if __name__ == "__main__":
    main()
