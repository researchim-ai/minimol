"""Fixed equal-weight three-member local ensemble;no trained mixture or source weights at serving."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from minimol import research_rna_pretrained as models
from minimol import research_rna_transfer_recipe as recipe
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

ASSAY = "GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U"


def load_member(item):
    root = workspace_path(item["path"], "artifacts")
    if sha256_file(root / "report.json") != item["report_sha256"]:
        raise ValueError("ensemble member report changed")
    r = read_json(root / "report.json")
    if (
        r["schema"] != "minimol_rna_pretrained_model_v1"
        or r["code_sha256"] != sha256_file(models.__file__)
        or r["dependencies"] != models.dependencies()
        or r["completed_epochs"] != 90
    ):
        raise ValueError("complete pinned own member required")
    for name, sha in r["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError("ensemble member artifact changed")
    # Full result state is sufficient:do NOT load old50nt initialization weights at inference.
    model = (
        models.FullGated() if r["family"] == "gated63k" else models.masked.network("masked_optimus")
    )
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, read_json(root / "normalization.json"), r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_rna_compact_ensemble_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["model_runtime_sha256"] != sha256_file(models.__file__)
        or r["weights"] != [1 / 3] * 3
        or len(r["members"]) != 3
    ):
        raise ValueError("fixed ensemble/runtime changed")
    loaded = [load_member(item) for item in r["members"]]
    if (
        [x[2]["seed"] for x in loaded] != [11, 29, 47]
        or any(x[2]["family"] != r["family"] for x in loaded)
        or sum(x[2]["parameters"] for x in loaded) != r["parameters"]
        or any(x[1] != loaded[0][1] for x in loaded)
    ):
        raise ValueError("fixed ensemble seed/family/scaler/parameter budget changed")
    return loaded, r


def predict(run, records):
    if not records or any(r.get("assay_id") != ASSAY for r in records):
        raise ValueError("matched variable assay required")
    models.setup("cpu")
    loaded, _ = runtime(run)
    x, m = models.tensors([r["sequence"] for r in records], "cpu")
    p = np.mean([models.outputs(model, x, m, stats) for model, stats, _ in loaded], axis=0)
    return [dict(prediction=float(v), units="ribosomes_per_mRNA") for v in p]


def build(config, plan, out, *, family="gated63k"):
    if family not in {"gated63k", "reference"}:
        raise ValueError("fixed ensemble family required")
    r = recipe.compute(config)
    if r["phase"] != "confirmation" or not r["seed11_gate_passed"]:
        raise ValueError("completed seed11-gated confirmation required")
    p = read_json(plan)
    if (
        p["identity"] != digest({k: v for k, v in p.items() if k != "identity"})
        or p["weights"] != [1 / 3] * 3
        or p["seeds"] != [11, 29, 47]
    ):
        raise ValueError("predeclared equal-weight plan required")
    c = read_json(config)
    proto = read_json(c["protocol"]["path"])
    data = workspace_path(proto["data"], "artifacts")
    if (
        sha256_file(p["primary_singlemodel_protocol"]) != p["primary_protocol_sha256"]
        or p["primary_protocol_sha256"] != c["protocol"]["sha256"]
    ):
        raise ValueError("ensemble primary protocol changed")
    v = pd.read_parquet(data / "validation.parquet")
    members = r["models"][family]
    loaded = [load_member(item) for item in members]
    models.setup("cpu")
    x, m = models.tensors(v.sequence, "cpu")
    values = np.mean([models.outputs(model, x, m, stats) for model, stats, _ in loaded], axis=0)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    pd.DataFrame(dict(record_id=v.record_id, target=v.value, prediction=values)).to_parquet(
        out / "validation_predictions.parquet", index=False
    )
    report = dict(
        schema="minimol_rna_compact_ensemble_v1",
        family=family,
        members=members,
        weights=[1 / 3] * 3,
        parameters=sum(a[2]["parameters"] for a in loaded),
        data=str(data),
        data_report_sha256=sha256_file(data / "report.json"),
        validation=models.metrics_runtime.metrics(v.value.to_numpy(float), values),
        code_sha256=sha256_file(__file__),
        model_runtime_sha256=sha256_file(models.__file__),
        plan_sha256=sha256_file(plan),
        files={
            "validation_predictions.parquet": sha256_file(out / "validation_predictions.parquet")
        },
        heldout_labels_parsed=False,
        human_labels_parsed=False,
        publication=False,
        scope="secondary exploratory equal-weight ensemble after seed11gate;not singlemodel or same-training-budget or freshblind/SOTAclaim",
    )
    write_json(out / "report.json", report)
    write_json(
        out / "model_card.json",
        dict(
            schema="minimol_rna_compact_ensemble_card_v1",
            report=report,
            source_rights="LOCAL_USE;no release approval",
        ),
    )
    return report


def verify(run):
    models.setup("cpu")
    _, r = runtime(run)
    root = workspace_path(run, "artifacts")
    data, _ = models.checked_data(r["data"])
    if sha256_file(data / "report.json") != r["data_report_sha256"]:
        raise ValueError("ensemble data changed")
    if r["files"] != {
        "validation_predictions.parquet": sha256_file(root / "validation_predictions.parquet")
    }:
        raise ValueError("ensemble prediction artifact changed")
    v = pd.read_parquet(data / "validation.parquet")
    saved = pd.read_parquet(root / "validation_predictions.parquet")
    p = np.array(
        [
            x["prediction"]
            for x in predict(run, [dict(sequence=s, assay_id=ASSAY) for s in v.sequence])
        ]
    )
    if (
        saved.record_id.tolist() != v.record_id.tolist()
        or not np.array_equal(saved.target, v.value)
        or not np.allclose(p, saved.prediction, atol=1e-5, rtol=0)
        or models.metrics_runtime.metrics(
            saved.target.to_numpy(float), saved.prediction.to_numpy(float)
        )
        != r["validation"]
    ):
        raise ValueError("ensemble replay/metrics changed")
    return dict(
        status="VERIFIED_FIXED_ENSEMBLE",
        rows=len(v),
        parameters=r["parameters"],
        max_prediction_difference=float(abs(p - saved.prediction).max()),
        heldout_labels_parsed=False,
        human_labels_parsed=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("build")
    t.add_argument("config")
    t.add_argument("--plan", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--family", choices=["gated63k", "reference"], default="gated63k")
    t = sub.add_parser("verify")
    t.add_argument("run")
    a = p.parse_args(argv)
    try:
        r = (
            verify(a.run)
            if a.command == "verify"
            else build(a.config, a.plan, a.out, family=a.family)
        )
        print(json.dumps(r, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"rna-compact-ensemble: {error}\n")


if __name__ == "__main__":
    main()
