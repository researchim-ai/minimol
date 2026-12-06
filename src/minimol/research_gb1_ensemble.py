"""Fixed mean of three GB1 seeds;no learned mixture or test-dependent selection."""

import argparse
import json

import numpy as np

from minimol import research_gb1 as gb1
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def load_members(items):
    if len(items) != 3:
        raise ValueError("all fixed three seeds required")
    loaded = []
    for item in items:
        root = workspace_path(item["path"], "artifacts")
        if sha256_file(root / "report.json") != item["report_sha256"]:
            raise ValueError("ensemble member report changed")
        loaded.append(gb1.runtime(root))
    if [r["seed"] for _, _, r in loaded] != gb1.SEEDS:
        raise ValueError("fixed seed11/29/47 order required")
    if any(
        (r["reference"], r["sites_zero_based"], r["protocol_sha256"], stats)
        != (
            loaded[0][2]["reference"],
            loaded[0][2]["sites_zero_based"],
            loaded[0][2]["protocol_sha256"],
            loaded[0][1],
        )
        for _, stats, r in loaded
    ):
        raise ValueError("matched reference/protocol/TRAIN scaler required")
    return loaded


def build(config, out):
    config = read_json(config)
    if config.get("schema") != "minimol_gb1_ensemble_plan_v1" or config["weights"] != [1 / 3] * 3:
        raise ValueError("fixed equal-weight GB1 ensemble plan required")
    loaded = load_members(config["members"])
    protocol = workspace_path(config["protocol"], "configs")
    p = read_json(protocol)
    if (
        p["ensemble_weights"] != config["weights"]
        or sha256_file(protocol) != loaded[0][2]["protocol_sha256"]
    ):
        raise ValueError(
            "ensemble must match weights predeclared in the original training protocol"
        )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_gb1_ensemble_v1",
        assay_id=gb1.ASSAY,
        members=config["members"],
        weights=config["weights"],
        parameters=sum(r["parameters"] for _, _, r in loaded),
        code_sha256=sha256_file(__file__),
        model_runtime_sha256=sha256_file(gb1.__file__),
        rights="LOCAL_USE",
        publication=False,
        scope="Three own GB1 seeds,fixed mean,not singlemodel;one protein and unseen two-site contexts,not protein-family transfer",
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_gb1_ensemble_v1"
        or r["weights"] != [1 / 3] * 3
        or r["code_sha256"] != sha256_file(__file__)
        or r["model_runtime_sha256"] != sha256_file(gb1.__file__)
    ):
        raise ValueError("GB1 ensemble/runtime changed")
    loaded = load_members(r["members"])
    if sum(member["parameters"] for _, _, member in loaded) != r["parameters"]:
        raise ValueError("full ensemble parameter budget mismatch")
    return r


def predict(run, records):
    report = runtime(run)
    values = np.array(
        [
            [r["prediction"] for r in gb1.predict(item["path"], records)]
            for item in report["members"]
        ]
    )
    return [
        dict(
            prediction=float(mean),
            seed_disagreement_std=float(std),
            units="ProteinGym_DMS_score",
            assay_id=gb1.ASSAY,
            model_count=3,
            uncertainty_kind="seed disagreement,not calibrated biological uncertainty",
        )
        for mean, std in zip(values.mean(0), values.std(0), strict=True)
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
    try:
        result = (
            build(args.config, args.out)
            if args.command == "build"
            else dict(
                status="VERIFIED_FIXED_GB1_ENSEMBLE", parameters=runtime(args.run)["parameters"]
            )
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"gb1-ensemble: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
