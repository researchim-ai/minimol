"""One terminal verdict per TRAIN target;not a hidden-library step-search oracle."""

import argparse
import json
import os

from minimol import research_retro_verify as core
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def terminal(source, task_path, submission_path, out):
    source = workspace_path(source, "data/raw")
    task_path = workspace_path(task_path, "artifacts")
    submission_path = workspace_path(submission_path, "artifacts")
    task = core.RetroTask.model_validate(read_json(task_path))
    if task.split != "train":
        raise ValueError(
            "initial corpus terminal accepts TRAIN tasks only;evaluation/search adapter not admitted"
        )
    src = read_json(source / "report.json")
    if src.get("schema") != "minimol_retro_runtime_source_v2" or src["private_evaluation_acquired"]:
        raise ValueError("reviewed TRAIN-only evidence required")
    key = digest(
        dict(
            target=core.canonical(task.target_smiles),
            stock_id=task.stock_id,
            source_sha256=sha256_file(source / "report.json"),
        )
    )
    ledger = workspace_path("artifacts/retro_corpus_v1/terminal_ledger", "artifacts")
    ledger.mkdir(parents=True, exist_ok=True)
    record = ledger / f"{key}.json"
    identity = digest(dict(task=task.model_dump(), submission_sha256=sha256_file(submission_path)))
    try:
        fd = os.open(record, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        old = read_json(record)
        if old.get("identity") != identity or "verdict" not in old:
            raise ValueError(
                "terminal budget spent or in progress;no alternative hidden-library probes"
            )
        verdict = old["verdict"]
    else:
        with os.fdopen(fd, "w") as handle:
            json.dump(dict(identity=identity, status="RESERVED"), handle)
        evidence = core.Evidence.load(source)
        result = core.verify(task.model_dump(), read_json(submission_path), evidence)
        verdict = dict(
            schema="minimol_retro_terminal_v1",
            solved=result["solved"],
            scope=result["scope"],
            target_budget=1,
            private_evaluation_read=False,
            source_report_sha256=sha256_file(source / "report.json"),
            code_sha256=sha256_file(__file__),
            verifier_sha256=sha256_file(core.__file__),
            contract_scope="Research tool admission,not a filesystem/security sandbox or upstream-equivalent search environment",
        )
        write_json(record, dict(identity=identity, status="COMPLETE", verdict=verdict))
    write_json(cache_destination(out, "artifacts"), verdict)
    return verdict


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--task", required=True)
    p.add_argument("--submission", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(terminal(a.source, a.task, a.submission, a.out), indent=2))


if __name__ == "__main__":
    main()
