"""Equal-budget visible-template search with terminal route revalidation."""

import argparse
import heapq
import json
import time

import numpy as np
from rdkit import Chem

from minimol import research_retro_tools as tools
from minimol import research_retro_train as train
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file

BUDGET = dict(
    template_calls=128,
    per_expansion_calls=24,
    options=16,
    expanded_nodes=32,
    beam_width=8,
    max_frontier=16,
)


def frontier(task, steps, stock):
    by = {s["product"]: s["reactants"] for s in steps}
    target = tools.core.canonical(task.target_smiles)
    visiting = set()
    visited = set()
    post = []

    def walk(s):
        if s in visiting:
            raise ValueError("cyclic partial route")
        if s in visited:
            return
        visiting.add(s)
        for child in by.get(s, []):
            walk(child)
        visiting.remove(s)
        visited.add(s)
        post.append(s)

    walk(target)
    if set(by) - visited:
        raise ValueError("unreachable partial steps")
    depth = {target: 0}
    for s in reversed(post):
        for child in by.get(s, []):
            depth[child] = max(depth.get(child, 0), depth[s] + 1)
    unresolved = []
    for s in visited:
        if depth[s] > task.max_depth:
            raise ValueError("depth constraint violated")
        if s not in by and s not in stock:
            if depth[s] >= task.max_depth:
                raise ValueError("nonstock leaf cannot close within depth")
            unresolved.append(s)
    if len(unresolved) > 16:
        raise ValueError("frontier budget exceeded")
    return sorted(unresolved), depth


def solve(proposer, public, score_fn, *, budget=None):
    b = BUDGET if budget is None else budget
    if set(b) != set(BUDGET) or any(
        type(v) is not int or not 1 <= v <= BUDGET[k] for k, v in b.items()
    ):
        raise ValueError("bounded search contract required")
    started = time.monotonic()
    calls = expanded = inferences = 0
    try:
        task = tools.public_task(public)
    except ValueError as error:
        return dict(
            solved=False,
            supported_task=False,
            reason=str(error),
            template_calls=0,
            expanded_nodes=0,
            wall_seconds=time.monotonic() - started,
        )
    stock = proposer.stock - {tools.core.canonical(s) for s in task.constraints.excluded_stock}
    if tools.core.canonical(task.target_smiles) in stock:
        return dict(
            solved=False,
            supported_task=False,
            reason="target already in stock,outside source pilot",
            template_calls=0,
            expanded_nodes=0,
            wall_seconds=time.monotonic() - started,
        )
    queue = [(0.0, 0, [], 0.0)]
    serial = 0
    seen = set()
    invalid = 0
    while queue and calls < b["template_calls"] and expanded < b["expanded_nodes"]:
        _, _, steps, path_loss = heapq.heappop(queue)
        try:
            unresolved, depth = frontier(task, steps, stock)
        except ValueError:
            continue
        product = max(unresolved, key=lambda s: (Chem.MolFromSmiles(s).GetNumHeavyAtoms(), s))
        proposal = proposer.propose(
            product, min(b["per_expansion_calls"], b["template_calls"] - calls), b["options"]
        )
        calls += proposal["template_calls"]
        expanded += 1
        if not proposal["options"]:
            continue
        arrays = tools.state_features(
            proposer, public, product, proposal["options"], depth=depth[product]
        )
        valid = arrays[-1]
        if not valid.any():
            continue
        scores = np.asarray(score_fn(arrays), float)
        if scores.shape != (tools.OPTIONS,) or not np.isfinite(scores[valid]).all():
            raise ValueError("finite valid policy scores required")
        inferences += 1
        scores = np.where(valid, scores, -np.inf)
        prob = np.zeros_like(scores)
        weights = np.exp(scores[valid] - scores[valid].max())
        prob[valid] = weights / weights.sum()
        for j in np.argsort(-scores, kind="stable"):
            if not valid[j]:
                continue
            option = proposal["options"][int(j)]
            new = steps + [
                dict(
                    product=product,
                    reactants=option["reactants"],
                    template_id=option["template_id"],
                )
            ]
            key = tuple(sorted((s["product"], tuple(s["reactants"])) for s in new))
            if key in seen:
                continue
            seen.add(key)
            try:
                left, _ = frontier(task, new, stock)
            except ValueError:
                continue
            if len(left) > b["max_frontier"]:
                continue
            if not left:
                verdict = tools.verify_route(proposer, public, new)
                if not verdict["solved"]:
                    invalid += 1
                return dict(
                    solved=bool(verdict["solved"]),
                    supported_task=True,
                    template_calls=calls,
                    expanded_nodes=expanded,
                    policy_calls=inferences,
                    verification_template_calls=len(new),
                    invalid_closed_candidates=invalid,
                    wall_seconds=time.monotonic() - started,
                    steps=new,
                    verdict=verdict,
                )
            loss = path_loss - float(np.log(max(prob[j], 1e-12)))
            priority = len(left) + 0.1 * len(new) + 0.05 * loss
            serial += 1
            heapq.heappush(queue, (priority, serial, new, loss))
        queue = heapq.nsmallest(b["beam_width"], queue)
        heapq.heapify(queue)
    return dict(
        solved=False,
        supported_task=True,
        reason="budget exhausted or unresolved frontier",
        template_calls=calls,
        expanded_nodes=expanded,
        policy_calls=inferences,
        verification_template_calls=0,
        wall_seconds=time.monotonic() - started,
        steps=[],
    )


def policy(name, loaded):
    if name in ["frequency", "stock"]:
        return lambda arrays: train.control_scores([a[None] for a in arrays])[name][0]
    models = (
        [loaded[s] for s in train.SEEDS]
        if name == "ensemble"
        else [loaded["linear11"] if name == "linear11" else loaded[int(name.replace("seed", ""))]]
    )

    def score(arrays):
        return np.mean([train.infer(m, [a[None] for a in arrays])[0] for m in models], 0)

    return score


def benchmark(config, out):
    train.setup("cpu")
    cfg = read_json(config)
    if (
        cfg.get("schema") != "minimol_retro_search_plan_v1"
        or cfg["budget"] != BUDGET
        or cfg["policies"]
        != ["frequency", "stock", "seed11", "seed29", "seed47", "ensemble", "linear11"]
    ):
        raise ValueError("fixed equal-budget search plan required")
    proposer = tools.Proposer.load(cfg["templates"], cfg["source"])
    loaded = {}
    for item in cfg["models"]:
        if sha256_file(item["path"] + "/report.json") != item["report_sha256"]:
            raise ValueError("search model report changed")
        model, r = train.runtime(item["path"])
        if r["kind"] != "retro_rank":
            raise ValueError("three matching RetroRank seeds required")
        loaded[r["seed"]] = model
    if set(loaded) != set(train.SEEDS):
        raise ValueError("all fixed search seeds required")
    item = cfg["linear_control"]
    if sha256_file(item["path"] + "/report.json") != item["report_sha256"]:
        raise ValueError("linear control identity changed")
    model, control = train.runtime(item["path"])
    if control["kind"] != "linear" or control["seed"] != 11:
        raise ValueError("fixed seed11 linear control required")
    loaded["linear11"] = model
    path = tools.workspace_path(cfg["public_source"], "data/raw") / "tasks-public/validation.jsonl"
    expected = read_json("configs/data/retroenv_curated_v1.json")["files"][
        "tasks-public/validation.jsonl"
    ]["sha256"]
    if sha256_file(path) != expected:
        raise ValueError("public validation tasks changed")
    tasks = [json.loads(line) for line in path.read_text().splitlines()]
    if len(tasks) != 150:
        raise ValueError("all150publicvalidation tasks required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(
        out / "lock.json",
        dict(
            config=cfg,
            code_sha256=sha256_file(__file__),
            tools_sha256=sha256_file(tools.__file__),
            public_tasks_sha256=expected,
            private_reference_answers_read=False,
        ),
    )
    results = []
    start = time.monotonic()
    with (out / "routes.jsonl").open("w") as sink:
        for i, task in enumerate(tasks):
            for name in cfg["policies"]:
                result = solve(proposer, task, policy(name, loaded))
                row = dict(task_id=task["task_id"], policy=name, **result)
                sink.write(json.dumps(row, allow_nan=False) + "\n")
                sink.flush()
                results.append({k: v for k, v in row.items() if k not in ["steps", "verdict"]})
            if (i + 1) % 25 == 0:
                print(
                    json.dumps(
                        dict(
                            processed_tasks=i + 1, of=150, elapsed_seconds=time.monotonic() - start
                        )
                    ),
                    flush=True,
                )
    summaries = {}
    for name in cfg["policies"]:
        rows = [r for r in results if r["policy"] == name]
        summaries[name] = dict(
            tasks=len(rows),
            supported_tasks=sum(r["supported_task"] for r in rows),
            solved=sum(r["solved"] for r in rows),
            closed_route_rate=float(np.mean([r["solved"] for r in rows])),
            mean_template_calls=float(np.mean([r["template_calls"] for r in rows])),
            mean_expanded_nodes=float(np.mean([r["expanded_nodes"] for r in rows])),
            wall_seconds=sum(r["wall_seconds"] for r in rows),
        )
    rng = np.random.default_rng(20261203)
    comparisons = {}
    ensemble = np.array([r["solved"] for r in results if r["policy"] == "ensemble"], float)
    for name in ["frequency", "stock", "linear11"]:
        baseline = np.array([r["solved"] for r in results if r["policy"] == name], float)
        delta = ensemble - baseline
        ix = rng.integers(150, size=(2000, 150))
        comparisons[name] = dict(
            ensemble_minus_control_rate=float(delta.mean()),
            paired_target_CI95=np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
        )
    report = dict(
        schema="minimol_retro_search_benchmark_v1",
        status="COMPLETE_EQUAL_BUDGET_DEVELOPMENT_SEARCH",
        metrics=summaries,
        comparisons=comparisons,
        budget=BUDGET,
        private_reference_answers_read=False,
        source_split="public validation;development benchmark,not original heldout",
        tools="visible-template RDKit achiral subset,no corpus retrieval,not full upstream RDChiral environment",
        cache_policy="deterministic proposals memoized across runs;logical template calls charged even on cache hits;walltime includes warm-cache advantage,not a fair speed claim",
        model_parameters=1403521,
        ensemble_parameters=4210563,
        elapsed_seconds=time.monotonic() - start,
        files={"routes.jsonl": sha256_file(out / "routes.jsonl")},
        code_sha256=sha256_file(__file__),
        publication=False,
        all_failures_in_denominator=True,
    )
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = benchmark(a.config, a.out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
