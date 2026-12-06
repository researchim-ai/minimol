"""Fixed three-seed real-reference CDS ensemble;all components counted."""

import argparse
import json

import numpy as np

from minimol import research_cds_reference as cds
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def members(items):
    if len(items) != 3:
        raise ValueError("all fixed CDS seeds required")
    loaded = []
    for item in items:
        root = workspace_path(item["path"], "artifacts")
        if sha256_file(root / "report.json") != item["report_sha256"]:
            raise ValueError("CDS member report changed")
        loaded.append(cds.runtime(root))
    if [r["seed"] for _, r in loaded] != cds.SEEDS or any(
        (r["protocol_sha256"], r["data_report_sha256"], r["width"], r["edge"])
        != (
            loaded[0][1]["protocol_sha256"],
            loaded[0][1]["data_report_sha256"],
            loaded[0][1]["width"],
            loaded[0][1]["edge"],
        )
        for _, r in loaded
    ):
        raise ValueError("matched fixed CDS protocol/data/geometry required")
    return loaded


def build(config, out):
    p = read_json(config)
    if p.get("schema") != "minimol_cds_reference_ensemble_plan_v1" or p["weights"] != [1 / 3] * 3:
        raise ValueError("fixed equal-weight CDS plan required")
    loaded = members(p["members"])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_cds_reference_ensemble_v1",
        members=p["members"],
        weights=p["weights"],
        parameters=sum(m["parameters"] for _, m in loaded),
        code_sha256=sha256_file(__file__),
        model_runtime_sha256=sha256_file(cds.__file__),
        rights="LOCAL_USE",
        publication=False,
        scope="Three own compact CDS models,fixed mean,not singlemodel;reference annotations,not full gene finder",
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_cds_reference_ensemble_v1"
        or r["weights"] != [1 / 3] * 3
        or r["code_sha256"] != sha256_file(__file__)
        or r["model_runtime_sha256"] != sha256_file(cds.__file__)
    ):
        raise ValueError("CDS ensemble/runtime changed")
    loaded = members(r["members"])
    if sum(m["parameters"] for _, m in loaded) != r["parameters"]:
        raise ValueError("CDS ensemble full parameter count mismatch")
    return loaded, r


def predict(run, records):
    loaded, r = runtime(run)
    # Use the frozen native input validation for every member;no source labels at serving.
    values = [cds.predict(item["path"], records) for item in r["members"]]
    return [
        dict(
            p_cds_plus=np.mean([v[i]["p_cds_plus"] for v in values], axis=0).tolist(),
            p_cds_minus=np.mean([v[i]["p_cds_minus"] for v in values], axis=0).tolist(),
            valid_center=values[0][i]["valid_center"],
            valid_mask=values[0][i]["valid_mask"],
            model_count=3,
            scope="reference-annotation estimate;not a full gene finder",
        )
        for i in range(len(records))
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("config")
    b.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("run")
    args = p.parse_args(argv)
    result = (
        build(args.config, args.out)
        if args.command == "build"
        else dict(
            status="VERIFIED_FIXED_CDS_ENSEMBLE", parameters=runtime(args.run)[1]["parameters"]
        )
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
