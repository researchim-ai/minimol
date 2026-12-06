"""Matched TRAIN controls,fixed seed mean and sealed assessment for AssayRank."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from minimol import research_assay_rank as rank
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def config(path):
    p = read_json(path)
    root, r = rank.load(p["data"])
    if (
        p.get("schema") != "minimol_assay_rank_protocol_v1"
        or sha256_file(root / "report.json") != p["data_report_sha256"]
    ):
        raise ValueError("pinned rank protocol required")
    return p, root, r


def controls(protocol, out):
    p, root, dr = config(protocol)
    source, manifest = rank.panel_data.load(workspace_path(p["assembly"], "data/processed"))
    if manifest["identity"] != dr["source_assembly_identity"]:
        raise ValueError("control source identity changed")
    train = pd.read_parquet(source / "train.parquet").set_index("entity_id")
    entities = read_json(root / "entities.json")
    t = pd.read_parquet(root / "train_inputs.parquet")
    selected = sorted(set(int(i) for ids in t["indices"] for i in ids))
    ids = [entities[i]["entity_id"] for i in selected]
    y = train.loc[ids, rank.ASSAYS].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError("only co-measured TRAIN labels may fit controls")
    data = np.load(root / "features.npz")
    x, mass = data["fingerprints"], data["mass"]
    linear = []
    for j in range(3):
        if len(np.unique(y[:, j])) != 2:
            raise ValueError("TRAIN two classes required")
        linear.append(
            LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=11).fit(
                x[selected], y[:, j]
            )
        )
    prior = y.mean(0).tolist()
    v = pd.read_parquet(root / "validation_inputs.parquet")
    labels = pd.read_parquet(root / "validation_labels.parquet")
    if v.record_id.tolist() != labels.record_id.tolist():
        raise ValueError("control validation labels misaligned")
    utility = rank.rewards(labels)
    arrays = rank.packed(v, x, mass)
    values = control_scores(v, x, linear, prior)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    joblib.dump(linear, out / "linear.joblib")
    write_json(out / "prior.json", dict(prior=prior))
    r = dict(
        schema="minimol_assay_rank_controls_v1",
        protocol_sha256=sha256_file(protocol),
        code_sha256=sha256_file(__file__),
        parameters=dict(prior=3, linear=sum(m.coef_.size + m.intercept_.size for m in linear)),
        train_molecules=len(selected),
        validation={k: rank.summary(v, utility, scores, arrays[2]) for k, scores in values.items()},
        files={n: sha256_file(out / n) for n in ["linear.joblib", "prior.json"]},
        test_labels_read=False,
        publication=False,
    )
    write_json(out / "report.json", r)
    return r


def control_scores(frame, fp, models, prior):
    probability = np.stack([m.predict_proba(fp)[:, 1] for m in models], 1)
    scores = {name: np.zeros((len(frame), 16)) for name in ["prior", "linear"]}
    for i, row in enumerate(frame.itertuples()):
        ids = np.asarray(row.indices, int)
        w = np.array(rank.queries()[row.query_index]["weights"], float)
        w /= abs(w).sum()
        scores["prior"][i, : len(ids)] = np.array(prior) @ w
        scores["linear"][i, : len(ids)] = probability[ids] @ w
    return scores


def members(items):
    if len(items) != 3:
        raise ValueError("three fixed seeds required")
    loaded = []
    for item in items:
        root = workspace_path(item["path"], "artifacts")
        if sha256_file(root / "report.json") != item["report_sha256"]:
            raise ValueError("member report changed")
        loaded.append(rank.runtime(root))
    if [r["seed"] for _, r in loaded] != rank.SEEDS or len(
        {r["protocol_sha256"] for _, r in loaded}
    ) != 1:
        raise ValueError("matched three seed protocol required")
    return loaded


def build(plan, out):
    p = read_json(plan)
    if p.get("schema") != "minimol_assay_rank_ensemble_plan_v1" or p["weights"] != [1 / 3] * 3:
        raise ValueError("fixed rank seed mean required")
    loaded = members(p["members"])
    protocol = workspace_path(p["protocol"], "configs")
    original = read_json(protocol)
    if (
        original["weights"] != p["weights"]
        or sha256_file(protocol) != loaded[0][1]["protocol_sha256"]
    ):
        raise ValueError("original frozen weights required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_assay_rank_ensemble_v1",
        members=p["members"],
        weights=p["weights"],
        parameters=sum(r["parameters"] for _, r in loaded),
        code_sha256=sha256_file(__file__),
        rank_runtime_sha256=sha256_file(rank.__file__),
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
        r.get("schema") != "minimol_assay_rank_ensemble_v1"
        or r["weights"] != [1 / 3] * 3
        or r["code_sha256"] != sha256_file(__file__)
        or r["rank_runtime_sha256"] != sha256_file(rank.__file__)
    ):
        raise ValueError("ensemble/runtime identity changed")
    loaded = members(r["members"])
    if sum(m["parameters"] for _, m in loaded) != r["parameters"]:
        raise ValueError("full ensemble parameter count changed")
    return r


def predict(run, records):
    r = runtime(run)
    outputs = [rank.predict(m["path"], records) for m in r["members"]]
    result = []
    for i, row in enumerate(outputs[0]):
        if row["abstain"]:
            result.append(row)
            continue
        mask = np.array(row["eligible"])
        scores = np.full(len(mask), -np.inf)
        scores[mask] = np.mean(
            [[v[i]["scores"][j] for j in np.flatnonzero(mask)] for v in outputs], 0
        )
        result.append(
            dict(
                row,
                option_index=int(scores.argmax()),
                scores=[float(x) if ok else None for x, ok in zip(scores, mask, strict=True)],
                model_count=3,
            )
        )
    return result


def assess(plan, out):
    rank.setup("cpu")
    plan = read_json(plan)
    p, root, dr = config(plan["protocol"])
    if plan.get("schema") != "minimol_assay_rank_assessment_plan_v1":
        raise ValueError("assessment plan required")
    loaded = members(plan["members"])
    if any(r["protocol_sha256"] != sha256_file(plan["protocol"]) for _, r in loaded):
        raise ValueError("assessment protocol changed")
    controls_root = workspace_path(plan["controls"], "artifacts")
    cr = read_json(controls_root / "report.json")
    if (
        sha256_file(controls_root / "report.json") != plan["controls_report_sha256"]
        or cr["code_sha256"] != sha256_file(__file__)
        or cr["protocol_sha256"] != sha256_file(plan["protocol"])
    ):
        raise ValueError("controls changed")
    for n, pin in cr["files"].items():
        if sha256_file(controls_root / n) != pin:
            raise ValueError("control weights changed")
    reference = cr["validation"]["prior"]["mean_regret"]
    mean = float(np.mean([r["validation"]["mean_regret"] for _, r in loaded]))
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    lock = dict(
        plan=plan,
        code_sha256=sha256_file(__file__),
        rank_runtime_sha256=sha256_file(rank.__file__),
        validation_gate="mean seed regret below TRAIN prior",
        mean_neural_regret=mean,
        prior_regret=reference,
        passed=mean < reference,
    )
    write_json(out / "lock.json", lock)
    if not lock["passed"]:
        r = dict(
            schema="minimol_assay_rank_assessment_v1",
            status="NO_GO_TEST_LABELS_NOT_OPENED",
            validation_gate=lock,
            publication=False,
        )
        write_json(out / "report.json", r)
        return r
    frame = pd.read_parquet(root / "test_inputs.parquet")
    data = np.load(root / "features.npz")
    x, mass = data["fingerprints"], data["mass"]
    arrays = rank.packed(frame, x, mass)
    scores = {f"seed{r['seed']}": rank.infer(model, arrays) for model, r in loaded}
    # Invalid options are -inf for all models;avoid invalid subtraction in replay.
    scores["ensemble"] = np.mean(list(scores.values()), 0)
    scores.update(
        control_scores(
            frame,
            x,
            joblib.load(controls_root / "linear.joblib"),
            read_json(controls_root / "prior.json")["prior"],
        )
    )
    np.savez_compressed(
        out / "predictions_before_labels.npz", record_ids=frame.record_id.to_numpy(str), **scores
    )
    labels = pd.read_parquet(root / "test_labels.parquet")
    if labels.record_id.tolist() != frame.record_id.tolist():
        raise ValueError("heldout labels misaligned")
    utility = rank.rewards(labels)
    metrics = {k: rank.summary(frame, utility, v, arrays[2]) for k, v in scores.items()}
    rng = np.random.default_rng(20261203)
    comparisons = {}
    for control in ["prior", "linear"]:
        a = metrics["ensemble"]["regret_by_pool"]
        b = metrics[control]["regret_by_pool"]
        keys = sorted(a)
        delta = np.array([a[k] - b[k] for k in keys])
        draw = rng.integers(len(delta), size=(2000, len(delta)))
        comparisons[control] = dict(
            mean_pool_regret_delta=float(delta.mean()),
            pool_bootstrap_CI95=np.quantile(delta[draw].mean(1), [0.025, 0.975]).tolist(),
            independent_pools=len(delta),
        )
    r = dict(
        schema="minimol_assay_rank_assessment_v1",
        status="ASSESSED_FROZEN_MODELS",
        metrics=metrics,
        comparisons=comparisons,
        single_parameters=loaded[0][1]["parameters"],
        ensemble_parameters=sum(r["parameters"] for _, r in loaded),
        counts=dr["counts"],
        scope=dr["scope"],
        validation_gate=lock,
        no_test_selection=True,
        source_ingestion_label_QC=True,
        publication=False,
    )
    write_json(out / "report.json", r)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["controls", "build", "assess"]:
        q = sub.add_parser(name)
        q.add_argument("config")
        q.add_argument("--out", required=True)
    q = sub.add_parser("verify")
    q.add_argument("run")
    a = p.parse_args(argv)
    if a.command == "controls":
        r = controls(a.config, a.out)
    elif a.command == "build":
        r = build(a.config, a.out)
    elif a.command == "assess":
        r = assess(a.config, a.out)
    else:
        r = dict(status="VERIFIED_ASSAY_RANK_ENSEMBLE", parameters=runtime(a.run)["parameters"])
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
