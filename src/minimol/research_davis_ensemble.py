"""Fixed Davis seed means and typed assessment adapter;no learned/test-selected mixture."""

import argparse
import json

import numpy as np

from minimol import research_davis_models as models
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def members(items):
    if len(items) != 3:
        raise ValueError("three fixed seeds required")
    loaded = []
    for item in items:
        root = workspace_path(item["path"], "artifacts")
        if sha256_file(root / "report.json") != item["report_sha256"]:
            raise ValueError("member report changed")
        loaded.append(models.runtime(root))
    if [r["seed"] for _, _, r in loaded] != models.SEEDS:
        raise ValueError("fixed seed11/29/47 order required")
    first = loaded[0]
    if any(
        (r["task"], r["kind"], r["protocol_sha256"], s)
        != (first[2]["task"], first[2]["kind"], first[2]["protocol_sha256"], first[1])
        for _, s, r in loaded
    ):
        raise ValueError("matched task/architecture/protocol/TRAIN scaler required")
    return loaded


def build(config, out):
    cfg = read_json(config)
    if cfg.get("schema") != "minimol_davis_ensemble_plan_v1" or cfg["weights"] != [1 / 3] * 3:
        raise ValueError("fixed equal-weight Davis plan required")
    loaded = members(cfg["members"])
    path = workspace_path(cfg["protocol"], "configs")
    p = read_json(path)
    if (
        p["ensemble_weights"] != cfg["weights"]
        or sha256_file(path) != loaded[0][2]["protocol_sha256"]
    ):
        raise ValueError("original predeclared mixture required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_davis_ensemble_v1",
        task=loaded[0][2]["task"],
        members=cfg["members"],
        weights=cfg["weights"],
        parameters=sum(r["parameters"] for _, _, r in loaded),
        code_sha256=sha256_file(__file__),
        model_runtime_sha256=sha256_file(models.__file__),
        rights="LOCAL_USE",
        publication=False,
        scope=loaded[0][2]["scope"],
        quality="training completion is not validation gate or superiority evidence",
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_davis_ensemble_v1"
        or r["weights"] != [1 / 3] * 3
        or r["code_sha256"] != sha256_file(__file__)
        or r["model_runtime_sha256"] != sha256_file(models.__file__)
    ):
        raise ValueError("Davis ensemble/runtime changed")
    loaded = members(r["members"])
    if (
        r["task"] != loaded[0][2]["task"]
        or sum(x["parameters"] for _, _, x in loaded) != r["parameters"]
    ):
        raise ValueError("task/full parameter count mismatch")
    return r


def predict(run, records):
    r = runtime(run)
    predictions = [models.predict(m["path"], records) for m in r["members"]]
    values = np.array([[x["prediction"] for x in rows] for rows in predictions])
    return [
        dict(
            predictions[0][i],
            prediction=float(mean),
            seed_disagreement_std=float(std),
            model_count=3,
            uncertainty_kind="seed disagreement,not calibrated uncertainty",
        )
        for i, (mean, std) in enumerate(zip(values.mean(0), values.std(0), strict=True))
    ]


def assess(config, out):
    cfg = read_json(config)
    if cfg.get("schema") != "minimol_davis_assessment_plan_v1":
        raise ValueError("pinned assessment plan required")
    for item in cfg["reports"]:
        if sha256_file(workspace_path(item["path"], "artifacts")) != item["sha256"]:
            raise ValueError("assessment input report changed")
    return models.evaluate(
        cfg["protocol"], cfg["runs"], cfg["controls"], out, cfg.get("neural_controls")
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["build", "assess"]:
        q = sub.add_parser(name)
        q.add_argument("config")
        q.add_argument("--out", required=True)
    q = sub.add_parser("verify")
    q.add_argument("run")
    args = parser.parse_args(argv)
    if args.command == "build":
        r = build(args.config, args.out)
    elif args.command == "assess":
        r = assess(args.config, args.out)
    else:
        r = dict(status="VERIFIED_DAVIS_FIXED_ENSEMBLE", parameters=runtime(args.run)["parameters"])
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
