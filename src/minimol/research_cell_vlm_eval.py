"""Frozen cell image/text seed means,matched controls and one heldout assessment."""

import argparse
import hashlib
import json

import numpy as np

from minimol import research_cell_vlm as cell
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def members(items, kind):
    if len(items) != 3:
        raise ValueError("three fixed cell seeds required")
    result = []
    for item in items:
        root = workspace_path(item["path"], "artifacts")
        if sha256_file(root / "report.json") != item["report_sha256"]:
            raise ValueError("cell member report changed")
        result.append(cell.runtime(root))
    if (
        [r["seed"] for _, r in result] != cell.SEEDS
        or any(r["kind"] != kind for _, r in result)
        or len({r["protocol_sha256"] for _, r in result}) != 1
    ):
        raise ValueError("matched kind/protocol/three-seed order required")
    if any(r["train_counts"] != result[0][1]["train_counts"] for _, r in result):
        raise ValueError("TRAIN prior cohort changed")
    return result


def build(config, out):
    p = read_json(config)
    if p.get("schema") != "minimol_cell_vlm_ensemble_plan_v1" or p["weights"] != [1 / 3] * 3:
        raise ValueError("fixed cell ensemble plan required")
    loaded = members(p["members"], p["kind"])
    protocol = workspace_path(p["protocol"], "configs")
    if (
        sha256_file(protocol) != loaded[0][1]["protocol_sha256"]
        or read_json(protocol)["weights"] != p["weights"]
    ):
        raise ValueError("original ensemble weights required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_cell_vlm_ensemble_v1",
        kind=p["kind"],
        members=p["members"],
        weights=p["weights"],
        parameters=sum(r["parameters"] for _, r in loaded),
        code_sha256=sha256_file(__file__),
        cell_runtime_sha256=sha256_file(cell.__file__),
        rights="LOCAL_USE",
        publication=False,
        scope=loaded[0][1]["scope"],
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_cell_vlm_ensemble_v1"
        or r["weights"] != [1 / 3] * 3
        or r["code_sha256"] != sha256_file(__file__)
        or r["cell_runtime_sha256"] != sha256_file(cell.__file__)
    ):
        raise ValueError("cell ensemble/runtime changed")
    loaded = members(r["members"], r["kind"])
    if sum(m["parameters"] for _, m in loaded) != r["parameters"]:
        raise ValueError("full ensemble parameter count mismatch")
    return r


def predict(run, records):
    r = runtime(run)
    outputs = [cell.predict(m["path"], records) for m in r["members"]]
    result = []
    probabilities = np.mean(
        [[list(row["probabilities"].values()) for row in rows] for rows in outputs], 0
    )
    for i, p in enumerate(probabilities):
        j = cell.PROMPTS.index(records[i]["text"])
        result.append(
            dict(
                class_name=cell.CLASSES[int(p.argmax())],
                probabilities=dict(zip(cell.CLASSES, map(float, p), strict=True)),
                queried_class=cell.CLASSES[j],
                query_probability=float(p[j]),
                model_count=3,
                scope=r["scope"],
                probability_scope="relative eight-class research score,not calibrated clinical probability",
            )
        )
    return result


def assess(config, out):
    cell.setup("cpu")
    plan = read_json(config)
    if plan.get("schema") != "minimol_cell_vlm_assessment_plan_v1":
        raise ValueError("pinned cell assessment plan required")
    p, root, dr = cell.protocol(plan["protocol"])
    loaded = {k: members(plan[k], k) for k in ["image_text", "vision_only"]}
    if any(
        r["protocol_sha256"] != sha256_file(plan["protocol"])
        for values in loaded.values()
        for _, r in values
    ):
        raise ValueError("assessment protocol changed")
    counts = np.array(loaded["image_text"][0][1]["train_counts"], float)
    prior = counts / counts.sum()
    majority = float(prior.max())
    gate = all(r["validation"]["accuracy"] > majority for _, r in loaded["image_text"])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    lock = dict(
        schema="minimol_cell_vlm_assessment_lock_v1",
        plan=plan,
        code_sha256=sha256_file(__file__),
        runtime_sha256=sha256_file(cell.__file__),
        validation_gate_passed=gate,
        TRAINmajority=majority,
        weights=p["weights"],
    )
    write_json(out / "lock.json", lock)
    if not gate:
        r = dict(
            schema="minimol_cell_vlm_assessment_v1",
            status="NO_GO_TEST_LABELS_NOT_OPENED",
            validation_gate=lock,
            publication=False,
        )
        write_json(out / "report.json", r)
        return r
    with np.load(root / "test_inputs.npz", allow_pickle=False) as f:
        x = f["images"]
    pred = {}
    for kind, values in loaded.items():
        for model, r in values:
            pred[f"{kind}_seed{r['seed']}"] = cell.infer(model, x)
        pred[kind + "_ensemble"] = np.mean([pred[f"{kind}_seed{s}"] for s in cell.SEEDS], 0)
    pred["text_only_TRAINprior"] = np.tile(prior, (len(x), 1))
    np.savez_compressed(out / "predictions_before_labels.npz", **pred)
    with np.load(root / "test_labels.npz", allow_pickle=False) as f:
        y = f["labels"]
    metrics = {k: cell.metrics(y, v) for k, v in pred.items()}
    # Cluster only exact pixels,not donors:patient/slide IDs are not supplied.
    hashes = np.array([hashlib.sha256(a.tobytes()).hexdigest() for a in x])
    unique, inverse = np.unique(hashes, return_inverse=True)
    rng = np.random.default_rng(20261203)
    draws = rng.integers(len(unique), size=(1000, len(unique)))
    comparisons = {}
    model = pred["image_text_ensemble"]
    index = np.arange(len(y))
    for control in ["vision_only_ensemble", "text_only_TRAINprior"]:
        reference = pred[control]
        nll = -np.log(np.clip(model[index, y], 1e-12, 1)) + np.log(
            np.clip(reference[index, y], 1e-12, 1)
        )
        accuracy = (model.argmax(1) == y).astype(float) - (reference.argmax(1) == y)
        count = np.bincount(inverse)
        result = {}
        for name, value in [("nll", nll), ("accuracy", accuracy)]:
            sums = np.bincount(inverse, weights=value)
            delta = sums[draws].sum(1) / count[draws].sum(1)
            result[name] = dict(
                image_text_minus_control=float(value.mean()),
                exact_pixel_bootstrap_CI95=np.quantile(delta, [0.025, 0.975]).tolist(),
            )
        comparisons[control] = result
    r = dict(
        schema="minimol_cell_vlm_assessment_v1",
        status="ASSESSED_FROZEN_MODELS",
        metrics=metrics,
        comparisons=comparisons,
        independent_pixel_groups=len(unique),
        donor_independence_verified=False,
        bootstrap_scope="exact-pixel clusters only;not donor/slide biological uncertainty",
        single_parameters=loaded["image_text"][0][1]["parameters"],
        ensemble_parameters=sum(r["parameters"] for _, r in loaded["image_text"]),
        vision_control_parameters=loaded["vision_only"][0][1]["parameters"],
        counts=dr["counts"],
        validation_removed=dr.get("validation_removed"),
        scope=dr["scope"],
        source_ingestion_label_QC=True,
        no_test_selection=True,
        validation_gate=lock,
        publication=False,
    )
    write_json(out / "report.json", r)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["build", "assess"]:
        q = sub.add_parser(name)
        q.add_argument("config")
        q.add_argument("--out", required=True)
    q = sub.add_parser("verify")
    q.add_argument("run")
    a = p.parse_args(argv)
    if a.command == "build":
        r = build(a.config, a.out)
    elif a.command == "assess":
        r = assess(a.config, a.out)
    else:
        r = dict(status="VERIFIED_CELL_VLM_ENSEMBLE", parameters=runtime(a.run)["parameters"])
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
