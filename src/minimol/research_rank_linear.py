"""Inference-only local packaging for the matched three-assay linear Rank control."""

import argparse
import json

import joblib
import numpy as np
from rdkit import rdBase

from minimol import research_assay_rank as rank
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def build(control, out):
    root = workspace_path(control, "artifacts")
    report = read_json(root / "report.json")
    if (
        report.get("schema") != "minimol_assay_rank_controls_v1"
        or sha256_file(root / "linear.joblib") != report["files"]["linear.joblib"]
    ):
        raise ValueError("pinned local rank control required")
    models = joblib.load(root / "linear.joblib")
    if len(models) != 3 or any(m.coef_.shape != (1, 1024) for m in models):
        raise ValueError("three full Morgan1024 models required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    import shutil

    shutil.copyfile(root / "linear.joblib", out / "linear.joblib")
    r = dict(
        schema="minimol_assay_rank_linear_v1",
        parameters=sum(m.coef_.size + m.intercept_.size for m in models),
        files={"linear.joblib": sha256_file(out / "linear.joblib")},
        code_sha256=sha256_file(__file__),
        rank_runtime_sha256=sha256_file(rank.__file__),
        rdkit_version=rdBase.rdkitVersion,
        source_control_report=dict(
            path=str(root / "report.json"), sha256=sha256_file(root / "report.json")
        ),
        no_training_directory_needed=True,
        rights="LOCAL_USE",
        publication=False,
        scope="Matched linear control;three measured in-vitro assays,40fixed queries,not clinical safety or generic bio reasoning",
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_assay_rank_linear_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["rank_runtime_sha256"] != sha256_file(rank.__file__)
        or r["rdkit_version"] != rdBase.rdkitVersion
        or sha256_file(root / "linear.joblib") != r["files"]["linear.joblib"]
    ):
        raise ValueError("linear rank runtime/model changed")
    return joblib.load(root / "linear.joblib"), r


def predict(run, records):
    models, r = runtime(run)
    outputs = []
    for row in records:
        if set(row.get("weights", {})) != set(rank.ASSAYS) or len(row["candidates"]) not in range(
            1, 17
        ):
            raise ValueError("one to16candidates and allthree assayweights required")
        w = [row["weights"][a] for a in rank.ASSAYS]
        limit = row.get("max_mw")
        if w not in rank.WEIGHTS or limit not in [None, 500.0]:
            raise ValueError("fixed40queries required")
        x, mass = rank.features(row["candidates"])
        mask = np.ones(len(x), bool) if limit is None else mass <= limit
        weights = np.array(w, float)
        weights /= abs(weights).sum()
        values = np.stack([m.predict_proba(x)[:, 1] for m in models], 1) @ weights
        outputs.append(
            dict(
                option_index=int(np.where(mask, values, -np.inf).argmax()) if mask.any() else -1,
                abstain=not bool(mask.any()),
                eligible=mask.tolist(),
                scores=[float(v) if ok else None for v, ok in zip(values, mask, strict=True)],
                scope=r["scope"],
            )
        )
    if not outputs:
        raise ValueError("nonempty records required")
    return outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("build")
    q.add_argument("control")
    q.add_argument("--out", required=True)
    q = sub.add_parser("verify")
    q.add_argument("run")
    a = p.parse_args(argv)
    r = (
        build(a.control, a.out)
        if a.command == "build"
        else dict(status="VERIFIED_RANK_LINEAR", parameters=runtime(a.run)[1]["parameters"])
    )
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
