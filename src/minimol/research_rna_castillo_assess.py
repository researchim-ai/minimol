"""Score only the prospectively allocated transfer lane;future dev/test remain unscored."""

import argparse

import numpy as np
import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_eval import COHORTS, inputs, score_cohort
from minimol.research_rna_castillo_eval import protocol as model_protocol
from minimol.research_rna_castillo_partition import role
from minimol.research_rna_castillo_source import verify as source_verify
from minimol.tracking import sha256_file


def protocol(path):
    c = read_json(path)
    if (
        c["schema"] != "minimol_rna_castillo_transfer_assessment_protocol_v2"
        or c["target_role"] != "transfer"
    ):
        raise ValueError("only prospectively allocated transfer lane may be scored")
    for name, digest in c["pins"].items():
        if sha256_file(WORKSPACE / name) != digest:
            raise ValueError("amended assessment dependency changed")
    return c


def cohorts(c):
    base = model_protocol(WORKSPACE / c["model_protocol"])
    predroot = (WORKSPACE / c["predictions"]).resolve()
    partition = (WORKSPACE / c["partition"]).resolve()
    if not all(
        p.is_relative_to((WORKSPACE / "artifacts").resolve()) for p in [predroot, partition]
    ):
        raise ValueError("local predictions and target-blind allocation required")
    pr = read_json(predroot / "report.json")
    pa = read_json(partition / "report.json")
    if (
        pr["status"] != "ALL_PREDICTIONS_SAVED_BEFORE_TARGETS"
        or pr["outcomes_numerically_decoded"]
        or pa["outcomes_numerically_decoded"]
    ):
        raise ValueError("completed target-blind predictions/allocation required")
    result = {}
    for cohort in COHORTS:
        p = partition / f"{cohort}_transfer_inputs.parquet"
        if sha256_file(p) != pa["files"][p.name]:
            raise ValueError("allocated input identity changed")
        frame = pd.read_parquet(p)
        if not frame.role.eq("transfer").all() or not frame.group_id.map(role).eq("transfer").all():
            raise ValueError("future dev/test groups must never be scored here")
        full = inputs(base, cohort)
        index = pd.Index(full.record_id).get_indexer(frame.record_id)
        if (index < 0).any() or frame.record_id.duplicated().any():
            raise ValueError("allocated input coverage mismatch")
        if not np.array_equal(full.iloc[index].sequence, frame.sequence):
            raise ValueError("allocated sequence identity changed")
        p = predroot / f"{cohort}_predictions.npz"
        if sha256_file(p) != pr["files"][p.name]:
            raise ValueError("frozen predictions changed")
        with np.load(p, allow_pickle=False) as archive:
            if not np.array_equal(archive["record_id"], full.record_id.to_numpy(str)):
                raise ValueError("full prediction ordering changed")
            values = {
                name: archive[name][index].copy() for name in archive.files if name != "record_id"
            }
        result[cohort] = (frame, values)
    return base, result


def assess(config, out):
    c = protocol(config)
    base, allocated = cohorts(c)
    raw, _ = source_verify(base["source"])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    results = {}
    for cohort, (frame, pred) in allocated.items():
        file, field = ("Fig_S14.csv", "MRL") if cohort == "n50" else ("Fig_S13.csv", "MRL_avg")
        # Raw columns stay strings;only allocated transfer source rows are numerically decoded.
        text = pd.read_csv(
            raw / file, usecols=["UTR", field], dtype=str, keep_default_na=False
        ).iloc[frame.source_row.to_numpy()]
        if not np.array_equal(text.UTR, frame.sequence):
            raise ValueError("source sequence/row alignment changed")
        y = pd.to_numeric(text[field], errors="coerce").to_numpy(float)
        pd.DataFrame(dict(record_id=frame.record_id, value=y)).to_parquet(
            out / f"{cohort}_transfer_labels.parquet", index=False
        )
        results[cohort] = score_cohort(frame, pred, y)
    report = dict(
        schema="minimol_rna_castillo_transfer_assessment_v2",
        status="COMPLETED_FROZEN_CROSS_LEADER_TRANSFER",
        primary_cohort="n50",
        primary="fixed3seedensemble_MAE_delta",
        target_role="transfer",
        results=results,
        primary_superiority_supported=results["n50"]["compact_primary_superiority_supported"],
        transfer_lane_consumed=True,
        development_targets_numerically_decoded=False,
        future_test_targets_numerically_decoded=False,
        predictions_saved_before_targets=True,
        amendment_before_any_target_decode=True,
        independent_laboratory=False,
        new_experimental_library=True,
        assay_identity_equals_training=False,
        new_model_fits=0,
        future_test_rows_scored=0,
        source_scalers_unchanged=True,
        automatic_publication=False,
        limitations=[
            "same research group,new5primeleader;notindependentlab",
            "suffix groups not genes/globalhomology",
            "conditionalCI for fixed models and observed experiment",
            "rawCSVcontains all outcome text;logical numeric-decoding/quarantine protocol,not a security sandbox",
        ],
        files={p.name: sha256_file(p) for p in out.iterdir()},
    )
    write_json(out / "report.json", report)
    return report


def verify(run, out):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("local transfer assessment required")
    r = read_json(root / "report.json")
    if r["schema"] != "minimol_rna_castillo_transfer_assessment_v2":
        raise ValueError("allocated transfer assessment required")
    for name, digest in r["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha256_file(p) != digest:
            raise ValueError("transfer result changed")
    c = protocol(root / "protocol.json")
    _, allocated = cohorts(c)
    results = {}
    for cohort, (frame, values) in allocated.items():
        labels = pd.read_parquet(root / f"{cohort}_transfer_labels.parquet")
        if not np.array_equal(labels.record_id, frame.record_id):
            raise ValueError("cached transfer labels misaligned")
        results[cohort] = score_cohort(frame, values, labels.value.to_numpy(float))
    if (
        results != r["results"]
        or r["primary_superiority_supported"]
        != results["n50"]["compact_primary_superiority_supported"]
    ):
        raise ValueError("transfer metrics/intervals mismatch")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    report = dict(
        schema="minimol_rna_castillo_transfer_verification_v2",
        status="PASS",
        source_report_sha256=sha256_file(root / "report.json"),
        metrics_and_intervals_recomputed=True,
        raw_targets_reopened=False,
        development_or_future_test_targets_decoded=False,
        new_model_fits=0,
    )
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    a = sub.add_parser("assess")
    a.add_argument("config")
    a.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("run")
    v.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.operation == "assess":
        assess(args.config, args.out)
    else:
        verify(args.run, args.out)


if __name__ == "__main__":
    main()
