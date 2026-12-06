"""Public per-task Retro search service over fixed visible assets and frozen models."""

import argparse
import json

from minimol import research_retro_search as search
from minimol import research_retro_train as train
from minimol.data.retroenv import RetroTask
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def solve(config, out):
    train.setup("cpu")
    cfg = read_json(config)
    if cfg.get("schema") != "minimol_retro_task_request_v1" or cfg["policy"] not in [
        "frequency",
        "stock",
        "seed11",
        "seed29",
        "seed47",
        "ensemble",
        "linear11",
    ]:
        raise ValueError("fixed public task/policy request required")
    task = RetroTask.model_validate(cfg["task"]).model_dump()
    tool = search.tools.Proposer.load(cfg["templates"], cfg["source"])
    loaded = {}
    reports = {}
    for item in cfg.get("models", []):
        if sha256_file(item["path"] + "/report.json") != item["report_sha256"]:
            raise ValueError("task model identity changed")
        model, r = train.runtime(item["path"])
        if tool.pins != r["assets"]["pins"]:
            raise ValueError("task proposal assets mismatch")
        key = "linear11" if r["kind"] == "linear" else r["seed"]
        if key in loaded:
            raise ValueError("duplicate task models")
        if key == "linear11" and r["seed"] != 11:
            raise ValueError("only predeclared seed11 linear reference")
        loaded[key] = model
        reports[str(key)] = item["report_sha256"]
    name = cfg["policy"]
    if name == "ensemble" and set(loaded) != set(train.SEEDS):
        raise ValueError("all fixed three seeds required for ensemble")
    if name.startswith("seed") and int(name[4:]) not in loaded:
        raise ValueError("requested seed missing")
    if name == "linear11" and "linear11" not in loaded:
        raise ValueError("linear model missing")
    r = search.solve(tool, task, search.policy(name, loaded))
    result = dict(
        schema="minimol_retro_task_result_v1",
        task_id=task["task_id"],
        policy=name,
        result=r,
        budget=search.BUDGET,
        assets=tool.pins,
        models=reports,
        private_reference_answers_read=False,
        code_sha256=sha256_file(__file__),
        search_runtime_sha256=sha256_file(search.__file__),
        scope="Achiral standard visible-template computational route,not a lab recipe,upstream official score or biological feasibility prediction",
        publication=False,
    )
    write_json(cache_destination(out, "artifacts"), result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(solve(a.config, a.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
