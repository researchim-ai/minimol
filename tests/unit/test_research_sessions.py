import json
from pathlib import Path

import pytest

from minimol import research_sessions as sessions
from minimol.hub.core import write_json


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    import minimol.hub.core as core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(sessions, "WORKSPACE", tmp_path)
    (tmp_path / "src/minimol").mkdir(parents=True)
    (tmp_path / "src/minimol/runtime.py").write_text("# version1\n")
    (tmp_path / "artifacts").mkdir()
    return tmp_path


def plan(jobs=None, budget=30):
    return dict(
        schema_version="minimol_research_session_v1",
        title="Measured research",
        wall_budget_seconds=budget,
        max_attempts_per_job=2,
        jobs=jobs
        or [
            dict(id="first", request=dict(operation="data.list", wall_seconds=10)),
            dict(
                id="second",
                request=dict(operation="data.list", wall_seconds=10),
                depends_on=["first"],
            ),
        ],
    )


def runner(monkeypatch, fail=None):
    calls = []

    def execute(request, out):
        calls.append((request, Path(out)))
        Path(out).mkdir(parents=True)
        status = "FAILED" if fail == len(calls) else "SUCCEEDED"
        report = dict(status=status, exit_code=1 if status == "FAILED" else 0)
        write_json(Path(out) / "report.json", report)
        return report

    monkeypatch.setattr(sessions.research, "execute", execute)
    return calls


def test_resume_only_failed_and_skips_successful_receipt(workspace, monkeypatch):
    calls = runner(monkeypatch, fail=2)
    root = workspace / "artifacts/session"
    sessions.create(plan(), root)
    assert sessions.run(root)["status"] == "INCOMPLETE"
    assert sessions.run(root, resume=True)["status"] == "SUCCEEDED"
    assert len(calls) == 3
    assert calls[-1][1].name == "attempt_2"
    assert calls[-1][1].parent.name == "second"
    assert sessions.run(root, resume=True)["status"] == "SUCCEEDED"
    assert len(calls) == 3


def test_tampered_successful_artifact_prevents_rerun(workspace, monkeypatch):
    calls = runner(monkeypatch)
    root = workspace / "artifacts/session"
    sessions.create(plan(), root)
    sessions.run(root)
    (root / "jobs/first/attempt_1/report.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt/artifacts"):
        sessions.run(root, resume=True)
    assert len(calls) == 2


def test_code_and_input_identity_changes_fail_closed(workspace, monkeypatch):
    runner(monkeypatch)
    path = workspace / "artifacts/input.json"
    path.write_text("{}")
    p = plan(
        [
            dict(
                id="first",
                request=dict(
                    operation="rna.bundle.verify", parameters={"bundle": str(path)}, wall_seconds=10
                ),
            )
        ]
    )
    root = workspace / "artifacts/session"
    sessions.create(p, root)
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="input identity"):
        sessions.run(root)
    path.write_text("{}")
    (workspace / "src/minimol/runtime.py").write_text("# changed")
    with pytest.raises(ValueError, match="code changed"):
        sessions.run(root)


def test_cancel_and_explicit_resume(workspace, monkeypatch):
    calls = runner(monkeypatch)
    root = workspace / "artifacts/session"
    sessions.create(plan(), root)
    sessions.cancel(root)
    assert sessions.inspect(root)["cancel_requested"]
    assert sessions.run(root)["status"] == "CANCELLED"
    assert not calls
    assert sessions.run(root, resume=True)["status"] == "SUCCEEDED"


def test_failed_dependency_blocks_child_but_independent_job_runs(workspace, monkeypatch):
    calls = runner(monkeypatch, fail=1)
    p = plan()
    p["jobs"].append(dict(id="independent", request=dict(operation="data.list", wall_seconds=10)))
    root = workspace / "artifacts/session"
    sessions.create(p, root)
    result = sessions.run(root)
    assert result["jobs"]["second"]["status"] == "BLOCKED_DEPENDENCY"
    assert result["jobs"]["independent"]["status"] == "SUCCEEDED"
    assert len(calls) == 2


def test_bindings_resolve_only_declared_dependency_output(workspace, monkeypatch):
    calls = runner(monkeypatch)
    p = plan(
        [
            dict(
                id="build",
                request=dict(
                    operation="rna.bundle.export",
                    parameters={"config": "configs/source.json"},
                    wall_seconds=10,
                ),
            ),
            dict(
                id="verify",
                request=dict(operation="rna.bundle.verify", wall_seconds=10),
                depends_on=["build"],
                bindings={"bundle": "build"},
            ),
        ]
    )
    (workspace / "configs").mkdir()
    (workspace / "configs/source.json").write_text("{}")
    root = workspace / "artifacts/session"
    sessions.create(p, root)
    assert sessions.run(root)["status"] == "SUCCEEDED"
    assert calls[-1][0]["parameters"]["bundle"] == str(root / "jobs/build/attempt_1/bundle")


def test_crashed_attempt_retains_reservation_and_gets_new_attempt(workspace, monkeypatch):
    runner(monkeypatch)
    root = workspace / "artifacts/session"
    sessions.create(plan(), root)
    state = json.loads((root / "state.json").read_text())
    state["status"] = "RUNNING"
    state["consumed_wall_seconds"] = 10.0
    state["jobs"]["first"] = dict(
        status="RUNNING", attempts=[dict(path=str(root / "jobs/first/attempt_1"), status="RUNNING")]
    )
    write_json(root / "state.json", state)
    result = sessions.run(root, resume=True)
    assert result["jobs"]["first"]["attempts"][0]["status"] == "INTERRUPTED"
    assert result["jobs"]["first"]["attempts"][1]["path"].endswith("attempt_2")
    assert result["consumed_wall_seconds"] >= 10


@pytest.mark.parametrize("bad", ["operation", "dependency", "budget", "binding"])
def test_invalid_plan_rejected(workspace, bad):
    p = plan()
    if bad == "operation":
        p["jobs"][0]["request"]["operation"] = "shell.execute"
    if bad == "dependency":
        p["jobs"][0]["depends_on"] = ["second"]
    if bad == "budget":
        p["wall_budget_seconds"] = 1
    if bad == "binding":
        p["jobs"][1]["bindings"] = {"source": "first"}
    with pytest.raises(ValueError):
        sessions.create(p, workspace / "artifacts/session")
    assert not (workspace / "artifacts/session").exists()


def test_one_active_writer_and_budget_exhaustion(workspace, monkeypatch):
    import fcntl

    runner(monkeypatch)
    root = workspace / "artifacts/session"
    sessions.create(plan(), root)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="active worker"):
            sessions.run(root)
    state = json.loads((root / "state.json").read_text())
    state["consumed_wall_seconds"] = 30.0
    write_json(root / "state.json", state)
    result = sessions.run(root)
    assert result["jobs"]["first"]["status"] == "BUDGET_EXHAUSTED"


def test_worker_crash_after_success_recovers_receipt_without_duplicate_job(workspace, monkeypatch):
    from minimol.hub.core import digest
    from minimol.tracking import sha256_file

    calls = runner(monkeypatch)
    root = workspace / "artifacts/session"
    sessions.create(plan(), root)
    state = json.loads((root / "state.json").read_text())
    destination = root / "jobs/first/attempt_1"
    destination.mkdir(parents=True)
    request = sessions.validate_plan(plan()).jobs[0].request.model_dump()
    write_json(destination / "request.json", request)
    for name in ["stdout.log", "stderr.log"]:
        (destination / name).write_text("")
    write_json(
        destination / "report.json",
        dict(
            schema="minimol_research_run_v1",
            status="SUCCEEDED",
            exit_code=0,
            operation="data.list",
            request_identity=digest(request),
            runner_sha256=sha256_file(sessions.research.__file__),
            files={
                name: sha256_file(destination / name)
                for name in ["request.json", "stdout.log", "stderr.log"]
            },
        ),
    )
    state["status"] = "RUNNING"
    state["consumed_wall_seconds"] = 10.0
    state["jobs"]["first"] = dict(
        status="RUNNING", attempts=[dict(path=str(destination), status="RUNNING")]
    )
    write_json(root / "state.json", state)
    result = sessions.run(root, resume=True)
    assert len(calls) == 1 and calls[0][1].parent.name == "second"
    assert len(result["jobs"]["first"]["attempts"]) == 1
    assert result["jobs"]["first"]["attempts"][0]["recovered_after_worker_interruption"]
