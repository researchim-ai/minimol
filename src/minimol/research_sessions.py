"""Persisted typed research DAGs with bounded jobs, receipts and cooperative cancellation."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from minimol import research
from minimol.hub.core import WORKSPACE, cache_destination, digest, read_json, write_json
from minimol.tracking import sha256_file

PATH_KEYS = {
    "resume",
    "assembly",
    "run",
    "input",
    "reference",
    "bundle",
    "export",
    "predictions",
    "config",
    "registry",
    "protocol",
    "plan",
    "suite",
}


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    request: research.Request
    depends_on: list[str] = Field(default_factory=list)
    bindings: dict[str, str] = Field(default_factory=dict)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["minimol_research_session_v1"]
    title: str = Field(min_length=1, max_length=300)
    wall_budget_seconds: int = Field(default=900, ge=1, le=3600)
    max_attempts_per_job: int = Field(default=2, ge=1, le=3)
    jobs: list[Job] = Field(min_length=1, max_length=32)


def runtime_identity():
    # Conservative pin over the installed local research implementation, not just its launcher.
    return {
        str(p.relative_to(WORKSPACE)): sha256_file(p)
        for p in sorted((WORKSPACE / "src/minimol").rglob("*.py"))
    }


def input_identity(path):
    path = Path(path).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("session input outside workspace")
    paths = [path] if path.is_file() else sorted(path.rglob("*"))
    if not path.exists() or len(paths) > 20000:
        raise ValueError("missing or oversized input tree")
    files = {}
    for item in paths:
        if item.is_symlink():
            raise ValueError("input symlinks are not supported")
        if item.is_file():
            files[str(item.relative_to(WORKSPACE))] = sha256_file(item)
    return digest(files)


def validate_plan(value):
    plan = Plan.model_validate(value)
    seen = {}
    if sum(j.request.wall_seconds for j in plan.jobs) > plan.wall_budget_seconds:
        raise ValueError("declared first attempts exceed session budget")
    for job in plan.jobs:
        if job.id in seen or len(set(job.depends_on)) != len(job.depends_on):
            raise ValueError("duplicate job/dependency")
        if not set(job.depends_on) <= seen.keys():
            raise ValueError(
                "dependencies must precede jobs; cycles/forward references are unsupported"
            )
        request = job.request
        if (
            request.schema_version != "minimol_research_request_v1"
            or request.operation not in research.TOOLS
        ):
            raise ValueError("unknown typed operation")
        spec = research.TOOLS[request.operation]
        if set(job.bindings) & request.parameters.keys():
            raise ValueError("parameter cannot have both literal and binding")
        keys = set(job.bindings) | request.parameters.keys()
        if not set(spec["required"]) <= keys or keys - set(spec["required"]) - set(
            spec["optional"]
        ):
            raise ValueError("missing or unknown request parameters")
        for key, parent in job.bindings.items():
            if (
                key not in PATH_KEYS
                or parent not in job.depends_on
                or not research.TOOLS[seen[parent].request.operation]["output"]
            ):
                raise ValueError(
                    "binding must use a direct dependency with a declared artifact output"
                )
        seen[job.id] = job
    return plan


def create(config, out):
    plan = validate_plan(read_json(config) if isinstance(config, (str, Path)) else config)
    root = cache_destination(out, "artifacts")
    runtime = runtime_identity()
    state = dict(
        schema="minimol_research_session_state_v1",
        plan_identity=digest(plan.model_dump()),
        runtime_identity=digest(runtime),
        status="PENDING",
        consumed_wall_seconds=0.0,
        jobs={j.id: dict(status="PENDING", attempts=[]) for j in plan.jobs},
        scope="Execution receipts are not scientific quality or publication permission.",
    )
    # Pin all literal path inputs at creation. prepare() performs the existing tool path checks at run time.
    state["literal_inputs"] = {}
    for job in plan.jobs:
        for value in research.TOOLS[job.request.operation].get("implicit_inputs", []):
            path = WORKSPACE / value
            state["literal_inputs"][str(path.resolve())] = input_identity(path)
        for key, value in job.request.parameters.items():
            if key in PATH_KEYS:
                path = Path(value)
                path = path if path.is_absolute() else WORKSPACE / path
                state["literal_inputs"][str(path.resolve())] = input_identity(path)
    root.mkdir(parents=True)
    write_json(root / "plan.json", plan.model_dump())
    write_json(root / "runtime.json", runtime)
    write_json(root / "state.json", state)
    return dict(
        status="CREATED",
        session=str(root),
        jobs=len(plan.jobs),
        plan_identity=state["plan_identity"],
    )


def checked(root):
    root = Path(root).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()) or not root.is_dir():
        raise ValueError("existing artifact session required")
    plan = validate_plan(read_json(root / "plan.json"))
    state = read_json(root / "state.json")
    if (
        state.get("schema") != "minimol_research_session_state_v1"
        or digest(plan.model_dump()) != state["plan_identity"]
    ):
        raise ValueError("session plan identity changed")
    if digest(read_json(root / "runtime.json")) != state["runtime_identity"]:
        raise ValueError("session runtime record changed")
    return root, plan, state


def inspect(root):
    root, plan, state = checked(root)
    return dict(
        state,
        session=str(root),
        cancel_requested=(root / "cancel.request").exists(),
        remaining_wall_seconds=max(0.0, plan.wall_budget_seconds - state["consumed_wall_seconds"]),
    )


def cancel(root):
    root, _, state = checked(root)
    write_json(root / "cancel.request", dict(plan_identity=state["plan_identity"], requested=True))
    return dict(
        status="CANCEL_REQUESTED",
        cancellation="cooperative;current bounded job may finish before worker stops",
    )


def _receipt_valid(attempt):
    root = Path(attempt["path"])
    if attempt.get("status") != "SUCCEEDED" or not (root / "report.json").is_file():
        return False
    return (
        sha256_file(root / "report.json") == attempt["receipt_sha256"]
        and input_identity(root) == attempt["artifacts_identity"]
    )


def bound_request(job, plan, state):
    request = job.request.model_dump()
    for key, parent in job.bindings.items():
        parent_attempt = state["jobs"][parent]["attempts"][-1]
        parent_job = next(j for j in plan.jobs if j.id == parent)
        output = research.TOOLS[parent_job.request.operation]["output"]
        request["parameters"][key] = str(Path(parent_attempt["path"]) / output)
    return request


def recover_finished_attempt(job, plan, state):
    attempt = state["jobs"][job.id]["attempts"][-1]
    path = Path(attempt["path"])
    if not (path / "report.json").is_file():
        return False
    report = read_json(path / "report.json")
    expected = bound_request(job, plan, state)
    if (
        report.get("schema") != "minimol_research_run_v1"
        or report.get("request_identity") != digest(expected)
        or report.get("runner_sha256") != sha256_file(research.__file__)
        or report.get("operation") != job.request.operation
    ):
        raise ValueError("interrupted attempt has an inconsistent completed receipt")
    if set(report["files"]) != {"request.json", "stdout.log", "stderr.log"}:
        raise ValueError("unexpected execution receipt files")
    for name, sha in report["files"].items():
        if sha256_file(path / name) != sha:
            raise ValueError("interrupted attempt receipt files changed")
    if read_json(path / "request.json") != expected:
        raise ValueError("interrupted request changed")
    if report["status"] != "SUCCEEDED" or report["exit_code"] != 0:
        return False
    attempt.update(
        status="SUCCEEDED",
        receipt_sha256=sha256_file(path / "report.json"),
        artifacts_identity=input_identity(path),
        recovered_after_worker_interruption=True,
    )
    state["jobs"][job.id]["status"] = "SUCCEEDED"
    return True


def run(root, *, resume=False):
    root, plan, state = checked(root)
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("session already has an active worker") from None
        # Re-read after acquiring the exclusive writer lock.
        root, plan, state = checked(root)
        if runtime_identity() != read_json(root / "runtime.json"):
            raise ValueError("code changed;create a new session instead of silently resuming")
        for path, sha in state["literal_inputs"].items():
            if input_identity(path) != sha:
                raise ValueError("input identity changed;create a new session")
        if state["status"] != "PENDING" and not resume:
            raise ValueError("existing session requires explicit resume")
        if resume and (root / "cancel.request").exists():
            (root / "cancel.request").unlink()
        for job in plan.jobs:
            current = state["jobs"][job.id]
            if current["status"] == "SUCCEEDED" and not _receipt_valid(current["attempts"][-1]):
                raise ValueError(
                    "successful receipt/artifacts changed;do not silently reuse or retrain"
                )
            if current["status"] == "RUNNING":
                if not recover_finished_attempt(job, plan, state):
                    current["status"] = "INTERRUPTED"
                    current["attempts"][-1]["status"] = "INTERRUPTED"
        state["status"] = "RUNNING"
        write_json(root / "state.json", state)
        for job in plan.jobs:
            current = state["jobs"][job.id]
            if current["status"] == "SUCCEEDED":
                continue
            if (root / "cancel.request").exists():
                state["status"] = "CANCELLED"
                break
            if any(state["jobs"][parent]["status"] != "SUCCEEDED" for parent in job.depends_on):
                current["status"] = "BLOCKED_DEPENDENCY"
                write_json(root / "state.json", state)
                continue
            if len(current["attempts"]) >= plan.max_attempts_per_job:
                current["status"] = "ATTEMPTS_EXHAUSTED"
                write_json(root / "state.json", state)
                continue
            if plan.wall_budget_seconds - state["consumed_wall_seconds"] < job.request.wall_seconds:
                current["status"] = "BUDGET_EXHAUSTED"
                write_json(root / "state.json", state)
                continue
            request = bound_request(job, plan, state)
            destination = root / "jobs" / job.id / f"attempt_{len(current['attempts']) + 1}"
            attempt = dict(path=str(destination), status="RUNNING")
            current["attempts"].append(attempt)
            current["status"] = "RUNNING"
            # Reserve the full bounded time before dispatch:crashes cannot erase consumed budget.
            state["consumed_wall_seconds"] += job.request.wall_seconds
            write_json(root / "state.json", state)
            started = time.monotonic()
            try:
                report = research.execute(request, destination)
                attempt["status"] = report["status"]
                attempt["receipt_sha256"] = sha256_file(destination / "report.json")
                attempt["artifacts_identity"] = input_identity(destination)
            except (OSError, ValueError, KeyError) as error:
                destination.mkdir(parents=True, exist_ok=True)
                attempt["status"] = "FAILED"
                write_json(
                    destination / "session_error.json",
                    dict(error_type=type(error).__name__, message=str(error)),
                )
            elapsed = time.monotonic() - started
            # Always charge at least the reservation on abnormal overruns;retain wall-clock cost.
            state["consumed_wall_seconds"] += elapsed - job.request.wall_seconds
            attempt["elapsed_seconds"] = elapsed
            current["status"] = attempt["status"]
            write_json(root / "state.json", state)
        if state["status"] != "CANCELLED":
            state["status"] = (
                "SUCCEEDED"
                if all(j["status"] == "SUCCEEDED" for j in state["jobs"].values())
                else "INCOMPLETE"
            )
        write_json(root / "state.json", state)
        return inspect(root)


def start(root, *, resume=False):
    root, _, _ = checked(root)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(WORKSPACE / "src"),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    with (root / "worker.log").open("a") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "minimol.research_sessions",
                "resume" if resume else "run",
                str(root),
            ],
            cwd=WORKSPACE,
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    return dict(
        status="WORKER_LAUNCHED",
        pid=child.pid,
        session=str(root),
        scope="Launch acknowledged;inspect persisted state for completion.",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    create_parser = sub.add_parser("create")
    create_parser.add_argument("config")
    create_parser.add_argument("--out", required=True)
    for name in ["inspect", "run", "resume", "cancel", "start"]:
        parser = sub.add_parser(name)
        parser.add_argument("session")
        if name == "start":
            parser.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    try:
        if args.command == "create":
            result = create(args.config, args.out)
        elif args.command in {"run", "resume"}:
            result = run(args.session, resume=args.command == "resume")
        elif args.command == "start":
            result = start(args.session, resume=args.resume)
        else:
            result = globals()[args.command](args.session)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if args.command in {"run", "resume"} and result["status"] != "SUCCEEDED" else 0
    except (OSError, ValueError, KeyError) as error:
        p.exit(2, f"research-session: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
