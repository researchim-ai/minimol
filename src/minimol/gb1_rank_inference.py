"""Frozen rank-trained GB1 inference and consumed-archive assessment."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import gb1_inference as legacy
from minimol import research_gb1 as gb1
from minimol import research_gb1_rank as rank
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_gb1_checks import intervals
from minimol.tracking import sha256_file


def export(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_gb1_rank_export_v1" or c["mode"] not in {"single", "ensemble"}:
        raise ValueError("pinned GB1 rank export required")
    roots, reports = {}, {}
    for role in ["screen", "confirmation"]:
        root = (WORKSPACE / c[role]).resolve()
        if not root.is_relative_to((WORKSPACE / "artifacts").resolve()) or sha256_file(root / "report.json") != c[role + "_report_sha256"]:
            raise ValueError("pinned local development reports required")
        roots[role], reports[role] = root, read_json(root / "report.json")
        if reports[role]["status"] != "DEVELOPMENT_COMPLETE":
            raise ValueError("complete screen/confirmation required")
    screen, confirmation = reports["screen"], reports["confirmation"]
    if confirmation["screen"]["report_sha256"] != c["screen_report_sha256"]:
        raise ValueError("confirmation does not match screen")
    protocol = read_json(roots["screen"] / "protocol.json")
    for role in roots:
        path = roots[role] / "protocol.json"
        if sha256_file(path) != reports[role]["files"][path.name] or read_json(path) != protocol:
            raise ValueError("frozen protocols differ")
    for path, digest in protocol["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("rank code changed")
    out = cache_destination(out, "artifacts")
    selected, members = screen["selected"]["recipe"], []
    verified = []
    for seed in [11] if c["mode"] == "single" else [11, 29, 47]:
        role = "confirmation" if seed == 47 else "screen"
        row = next(r for r in reports[role]["results"] if r["recipe"] == selected and r["seed"] == seed)
        path = roots[role] / (row["name"] + ".pt")
        if row["status"] != "FIT_COMPLETE" or sha256_file(path) != reports[role]["files"][path.name]:
            raise ValueError("pinned eligible weight required")
        verified.append((path, row))
    out.mkdir(parents=True)
    for path, row in verified:
        name = f"seed{row['seed']}.pt"
        shutil.copyfile(path, out / name)
        members.append(dict(file=name, seed=row["seed"], parameters=row["parameters"]))
    result = dict(schema="minimol_gb1_rank_bundle_v1", assay_id=gb1.ASSAY, recipe=selected,
                  reference=screen["reference"], sites_zero_based=screen["sites_zero_based"],
                  members=members, parameters=sum(m["parameters"] for m in members), aggregation="equal_value_mean",
                  units="ProteinGym_DMS_score", target_link="log1p(y/0.01);softplus prediction;0.01expm1 inverse",
                  code_pins=protocol["code_pins"] | {"src/minimol/gb1_inference.py": sha256_file(legacy.__file__)},
                  inference_code_sha256=sha256_file(__file__), screen_report_sha256=c["screen_report_sha256"],
                  confirmation_report_sha256=c["confirmation_report_sha256"],
                  source_scope="only measured Wu2016 GB1,not other proteins/Kd/probability;WT excluded from training",
                  rights_review="LICENSES/ProteinGym_GB1_Release_Review_v1.md", runtime_vendored=False,
                  test_previously_consumed=True, automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def load(bundle):
    root = Path(bundle).resolve()
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_gb1_rank_bundle_v1" or r["assay_id"] != gb1.ASSAY or r["aggregation"] != "equal_value_mean":
        raise ValueError("exact GB1 rank bundle required")
    if r["inference_code_sha256"] != sha256_file(__file__):
        raise ValueError("inference code changed")
    for path, digest in r["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("pinned rank runtime changed")
    if [m["seed"] for m in r["members"]] not in [[11], [11, 29, 47]]:
        raise ValueError("fixed seed11 single or full three-seed mean required")
    if set(r["files"]) != {f"seed{m['seed']}.pt" for m in r["members"]}:
        raise ValueError("inference-only tensors required")
    if len(r["sites_zero_based"]) != 4 or ''.join(r["reference"][j] for j in r["sites_zero_based"]) != "VDGV":
        raise ValueError("reviewed GB1 reference required")
    models = []
    for member in r["members"]:
        name = f"seed{member['seed']}.pt"
        if member["file"] != name or (root / name).is_symlink() or sha256_file(root / name) != r["files"][name]:
            raise ValueError("local pinned tensor payload required")
        model = rank.RankNet(r["recipe"]).eval()
        model.load_state_dict(torch.load(root / name, weights_only=True, map_location="cpu"))
        if sum(p.numel() for p in model.parameters()) != member["parameters"]:
            raise ValueError("parameter count changed")
        models.append(model)
    if sum(m["parameters"] for m in r["members"]) != r["parameters"]:
        raise ValueError("total parameter count changed")
    return r, models


def predict(bundle, records):
    r, models = load(bundle)
    variants = legacy.variants(records, r)
    codes = torch.from_numpy(gb1.codes(variants))
    values = np.array([rank.infer(model, codes) for model in models])
    return [dict(prediction=float(mean), assay_id=gb1.ASSAY, units="ProteinGym_DMS_score",
                 model_count=len(models), seed_disagreement_std=float(std) if len(models) > 1 else None,
                 uncertainty_kind="seed disagreement,not calibrated uncertainty" if len(models) > 1 else None,
                 wild_type_not_in_training=v == "VDGV")
            for mean, std, v in zip(values.mean(0), values.std(0), variants, strict=True)]


def assess(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_gb1_rank_assessment_config_v1" or sha256_file(__file__) != c["code_sha256"]:
        raise ValueError("frozen rank assessment required")
    screen = WORKSPACE / c["screen"]
    if sha256_file(screen / "report.json") != c["screen_report_sha256"]:
        raise ValueError("screen changed")
    protocol = read_json(screen / "protocol.json")
    _, meta, _, _ = rank.protocol(WORKSPACE / c["protocol"])
    if protocol != read_json(WORKSPACE / c["protocol"]):
        raise ValueError("matching development protocol required")
    data = WORKSPACE / read_json(WORKSPACE / protocol["development_protocol"])["data"]
    path = data / "test_inputs.parquet"
    if sha256_file(path) != meta["files"][path.name]:
        raise ValueError("test inputs changed")
    frame = pd.read_parquet(path)
    baseline = WORKSPACE / c["baseline_assessment"]
    if sha256_file(baseline / "report.json") != c["baseline_report_sha256"]:
        raise ValueError("frozen reference assessment changed")
    br = read_json(baseline / "report.json")
    path = baseline / "predictions_before_labels.npz"
    if sha256_file(path) != br["files"][path.name]:
        raise ValueError("frozen reference predictions changed")
    with np.load(path, allow_pickle=False) as arrays:
        if not np.array_equal(arrays["record_id"], frame.record_id):
            raise ValueError("reference input order mismatch")
        predictions = {name: arrays[name] for name in arrays.files if name != "record_id"}
    for mode in ["single", "ensemble"]:
        item = c["bundles"][mode]
        bundle = WORKSPACE / item["path"]
        if sha256_file(bundle / "report.json") != item["sha256"]:
            raise ValueError("rank bundle changed")
        report, _ = load(bundle)
        if report["screen_report_sha256"] != c["screen_report_sha256"]:
            raise ValueError("rank bundle from different screen")
        values = []
        for offset in range(0, len(frame), 4096):
            rows = [dict(assay_id=gb1.ASSAY, amino_acids=s) for s in frame.amino_acids.iloc[offset:offset+4096]]
            values.extend(r["prediction"] for r in predict(bundle, rows))
        predictions["rank_" + mode] = np.array(values)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    np.savez(out / "predictions_before_labels.npz", record_id=frame.record_id.to_numpy(str), **predictions)
    write_json(out / "prediction_receipt.json", dict(test_labels_decoded_here=False, test_previously_consumed=True,
               predictions_sha256=sha256_file(out / "predictions_before_labels.npz"), no_fitting_after_prediction=True))
    path = data / "test_labels.parquet"
    if sha256_file(path) != meta["files"][path.name]:
        raise ValueError("test labels changed")
    labels = pd.read_parquet(path)
    if not np.array_equal(labels.record_id, frame.record_id):
        raise ValueError("target order mismatch")
    y = labels.value.to_numpy(float)
    reference = br["rank_control"]
    primary = intervals(y, predictions["rank_single"], predictions[reference], frame.group_id.to_numpy(str))
    result = dict(schema="minimol_gb1_rank_assessment_v1", primary=primary, rank_control=reference,
                  status="ARCHIVED_RANK_GAIN" if primary["spearman_ci95"][0] > 0 else "NO_CONFIRMED_ARCHIVED_RANK_GAIN",
                  metrics={n: gb1.metrics(y, p) for n, p in predictions.items()}, test_rows=len(y),
                  primary_definition="seed11 rank_single Spearman minus frozen HGB rank control;ensemble secondary",
                  official_cv=False, heldout_protein=False, independent_claim=False,
                  test_previously_consumed=True, automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["export", "assess"]:
        p = commands.add_parser(name)
        p.add_argument("config")
        p.add_argument("--out", required=True)
    for name in ["predict", "verify"]:
        p = commands.add_parser(name)
        p.add_argument("bundle")
        if name == "predict":
            p.add_argument("--input", required=True)
            p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.command in {"export", "assess"}:
        result = (export if args.command == "export" else assess)(args.config, args.out)
    elif args.command == "predict":
        result = dict(records=predict(args.bundle, read_json(args.input)))
        write_json(cache_destination(args.out, "artifacts"), result)
    else:
        result = dict(status="VERIFIED", parameters=load(args.bundle)[0]["parameters"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
