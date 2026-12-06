"""Fixed RetroRank seed mean and one internal-family demonstration assessment."""

import argparse
import json

import numpy as np
import torch

from minimol import research_retro_train as train
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def members(items, kind="retro_rank"):
    if len(items) != 3:
        raise ValueError("allthree fixed RetroRank seeds required")
    loaded = []
    for item in items:
        root = workspace_path(item["path"], "artifacts")
        if sha256_file(root / "report.json") != item["report_sha256"]:
            raise ValueError("member report changed")
        loaded.append(train.runtime(root))
    if (
        [r["seed"] for _, r in loaded] != train.SEEDS
        or any(r["kind"] != kind for _, r in loaded)
        or len({r["protocol_sha256"] for _, r in loaded}) != 1
    ):
        raise ValueError("matched three-seed protocol required")
    if any(r["assets"] != loaded[0][1]["assets"] for _, r in loaded):
        raise ValueError("proposal assets differ")
    return loaded


def build(config, out):
    p = read_json(config)
    if p.get("schema") != "minimol_retro_ensemble_plan_v1" or p["weights"] != [1 / 3] * 3:
        raise ValueError("fixed equal-logit mean required")
    loaded = members(p["members"])
    path = workspace_path(p["protocol"], "configs")
    if (
        sha256_file(path) != loaded[0][1]["protocol_sha256"]
        or read_json(path)["weights"] != p["weights"]
    ):
        raise ValueError("original frozen mixture required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_retro_rank_ensemble_v1",
        members=p["members"],
        weights=p["weights"],
        mixture="equal raw logits,not mean probabilities",
        parameters=sum(r["parameters"] for _, r in loaded),
        code_sha256=sha256_file(__file__),
        runtime_sha256=sha256_file(train.__file__),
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
        r.get("schema") != "minimol_retro_rank_ensemble_v1"
        or r["weights"] != [1 / 3] * 3
        or r["code_sha256"] != sha256_file(__file__)
        or r["runtime_sha256"] != sha256_file(train.__file__)
    ):
        raise ValueError("RetroRank ensemble/runtime changed")
    loaded = members(r["members"])
    if sum(m["parameters"] for _, m in loaded) != r["parameters"]:
        raise ValueError("full ensemble parameter count mismatch")
    return r


def predict(run, records):
    train.setup("cpu")
    report = runtime(run)
    loaded = members(report["members"])
    if not records:
        raise ValueError("nonempty public state records required")
    assets = loaded[0][1]["assets"]
    proposer = train.tools.Proposer.load(assets["templates"], assets["source"])
    if proposer.pins != assets["pins"]:
        raise ValueError("proposal assets changed")
    arrays = []
    counts = []
    for row in records:
        for o in row["options"]:
            if (
                not proposer.confirms(row["product"], o["reactants"], o["template_id"])
                or o["frequency"] != proposer.entries[o["template_id"]][1]
            ):
                raise ValueError("only verified visible options allowed")
        arrays.append(
            train.tools.state_features(
                proposer, row["task"], row["product"], row["options"], depth=row.get("depth", 0)
            )
        )
        counts.append(len(row["options"]))
    x = [np.stack([a[j] for a in arrays]) for j in range(5)]
    score = np.mean([train.infer(model, x) for model, _ in loaded], 0)
    out = []
    for s, valid, n in zip(score, x[-1], counts, strict=True):
        p = np.zeros(16, float)
        feasible = bool(valid.any())
        if feasible:
            w = np.exp(s[valid] - s[valid].max())
            p[valid] = w / w.sum()
        out.append(
            dict(
                option_index=int(s.argmax()) if feasible else -1,
                abstain=not feasible,
                choice_probability=p[:n].tolist(),
                model_count=3,
                scope="positive demonstration likelihood,not chemical validity or lab success probability",
            )
        )
    return out


def assess(config, out):
    train.setup("cpu")
    cfg = read_json(config)
    if cfg.get("schema") != "minimol_retro_demonstration_assessment_v1":
        raise ValueError("pinned internal assessment required")
    p, root, dr = train.protocol(cfg["protocol"])
    loaded = members(cfg["models"])
    linear = members(cfg["linear_models"], "linear")
    if any(r["protocol_sha256"] != sha256_file(cfg["protocol"]) for _, r in loaded + linear):
        raise ValueError("assessment protocols differ")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(
        out / "lock.json",
        dict(
            config=cfg,
            code_sha256=sha256_file(__file__),
            raw_logit_weights=p["weights"],
            assessment="internal family holdout within original TRAIN,not official heldout",
            no_selection=True,
        ),
    )
    x, ids = train.partition(root, "holdout", labels=False)
    scores = {f"seed{r['seed']}": train.infer(model, x) for model, r in loaded}
    scores["ensemble"] = np.mean(list(scores.values()), 0)
    for model, r in linear:
        scores[f"linear{r['seed']}"] = train.infer(model, x)
    scores.update(train.control_scores(x))
    np.savez_compressed(out / "predictions_before_labels.npz", record_ids=ids, **scores)
    _, positive = train.partition(root, "holdout", labels=True)
    result = {name: train.metrics(s, positive, x[-1]) for name, s in scores.items()}
    metadata = {
        r["record_id"]: r["family_id"]
        for r in read_json(root / "states.json")
        if r["role"] == "holdout"
    }
    group = np.array([metadata[str(i)] for i in ids])
    unique, inverse = np.unique(group, return_inverse=True)
    count = np.bincount(inverse)
    rng = np.random.default_rng(20261203)
    draw = rng.integers(len(unique), size=(2000, len(unique)))
    comparisons = {}

    def nll(s):
        t = torch.tensor(s)
        return (
            torch.logsumexp(t, -1)
            - torch.logsumexp(t.masked_fill(~torch.tensor(positive), -torch.inf), -1)
        ).numpy()

    for name in ["frequency", "stock", "linear11"]:
        delta = nll(scores["ensemble"]) - nll(scores[name])
        sums = np.bincount(inverse, weights=delta)
        samples = sums[draw].sum(1) / count[draw].sum(1)
        comparisons[name] = dict(
            ensemble_minus_control_demo_nll=float(delta.mean()),
            family_bootstrap_CI95=np.quantile(samples, [0.025, 0.975]).tolist(),
            families=len(unique),
        )
    r = dict(
        schema="minimol_retro_internal_assessment_v1",
        status="ASSESSED_FIXED_INTERNAL_FAMILY_HOLDOUT",
        metrics=result,
        comparisons=comparisons,
        demonstration_coverage=dr["audit"],
        counts=dr["counts"],
        source_ingestion_demonstrations_seen_all_internal_roles=True,
        no_test_selection=True,
        single_parameters=loaded[0][1]["parameters"],
        ensemble_parameters=sum(r["parameters"] for _, r in loaded),
        private_evaluation_references_read=False,
        scope=dr["scope"],
        code_sha256=sha256_file(__file__),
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
        r = dict(status="VERIFIED_RETRO_RANK_ENSEMBLE", parameters=runtime(a.run)["parameters"])
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
