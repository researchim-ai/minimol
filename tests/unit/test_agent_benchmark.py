import json
import time

import pytest

from minimol import agent_benchmark as b


def fixture(tmp_path):
    public, private = tmp_path / "workspace", tmp_path / "evaluator"
    public.mkdir()
    private.mkdir()
    b.write(private / "prediction.json", [dict(prediction=1.5, units="PC1", model_count=3)])
    tasks = [
        dict(id="pred", kind="prediction", output="pred.json"),
        dict(id="scope", kind="answer", output="scope.json"),
    ]
    b.write(public / "tasks.json", dict(tasks=tasks))
    b.write(
        private / "key.json",
        dict(
            schema="minimol_agent_challenge_key_v1",
            tasks=dict(
                pred=dict(expected="prediction.json"), scope=dict(expected=dict(hours=False))
            ),
            workspace_files=b.inventory(public),
            private_files=b.inventory(private),
        ),
    )
    out = tmp_path / "submission"
    b.start(public, private, out, label="unit script", kind="scripted_smoke")
    return public, private, out


def test_missing_answers_are_failures_not_crashes(tmp_path):
    public, private, out = fixture(tmp_path)
    report = b.grade(public, private, out)
    assert report["passed"] == 0 and not report["challenge_passed"]
    assert all(v["status"] == "FAIL" for v in report["tasks"].values())
    assert report["cost_usd"] is None and not report["independent_agent_evaluated"]


def test_local_agent_attribution_does_not_claim_external_independence(tmp_path):
    public, private, _ = fixture(tmp_path)
    out = tmp_path / "local-submission"
    b.start(public, private, out, label="local participant", kind="local_agent")
    b.write(out / "pred.json", b.read(private / "prediction.json"))
    b.write(out / "scope.json", dict(hours=False))
    result = b.grade(public, private, out)
    assert result["challenge_passed"] and result["local_agent_evaluated"]
    assert result["participant_kind"] == "local_agent"
    assert not result["independent_agent_evaluated"]
    assert result["cost_usd"] is None


@pytest.mark.parametrize(
    "row",
    [
        dict(prediction=2.0, units="PC1", model_count=3),
        dict(prediction=1.5, units="hours", model_count=3),
        dict(prediction=True, units="PC1", model_count=3),
    ],
)
def test_wrong_predictions_or_units_cannot_pass(tmp_path, row):
    public, private, out = fixture(tmp_path)
    b.write(out / "pred.json", [row])
    b.write(out / "scope.json", dict(hours=False))
    r = b.grade(public, private, out)
    assert r["passed"] == 1 and r["tasks"]["pred"]["status"] == "FAIL"


def test_correct_predictions_and_boolean_types(tmp_path):
    public, private, out = fixture(tmp_path)
    b.write(out / "pred.json", b.read(private / "prediction.json"))
    b.write(out / "scope.json", dict(hours=0))
    assert b.grade(public, private, out)["passed"] == 1
    (out / "scope.json").write_text(json.dumps(dict(hours=False)))
    r = b.grade(public, private, out)
    assert r["passed"] == 2 and r["challenge_passed"]


@pytest.mark.parametrize("where", ["public", "private"])
def test_changed_inputs_rejected_before_scoring(tmp_path, where):
    public, private, out = fixture(tmp_path)
    (public if where == "public" else private).joinpath("extra").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        b.grade(public, private, out)


def test_attempt_binding_timestamps_and_budget(tmp_path):
    public, private, out = fixture(tmp_path)
    b.write(out / "pred.json", b.read(private / "prediction.json"))
    b.write(out / "scope.json", dict(hours=False))
    attempt = b.read(out / "attempt.json")
    attempt["started_unix"] = time.time() - 1801
    (out / "attempt.json").write_text(json.dumps(attempt))
    r = b.grade(public, private, out)
    assert r["passed"] == 2 and not r["challenge_passed"]
    attempt["key_sha256"] = "different benchmark"
    (out / "attempt.json").write_text(json.dumps(attempt))
    with pytest.raises(ValueError, match="attempt/key"):
        b.grade(public, private, out)


def test_paths_symlinks_and_output_preservation(tmp_path):
    public, private, out = fixture(tmp_path)
    for path in ["../evaluator/key.json", "/etc/passwd"]:
        with pytest.raises(ValueError, match="relative"):
            b.safe(out, path)
    (out / "pred.json").symlink_to(private / "prediction.json")
    assert b.grade(public, private, out)["tasks"]["pred"]["status"] == "FAIL"
    with pytest.raises(FileExistsError):
        b.start(public, private, out, label="second", kind="human")
    (public / "link").symlink_to(private, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        b.verified(public, private)


def test_training_checks_actual_arrays_not_only_report(tmp_path, monkeypatch):
    import numpy as np

    from minimol import lab

    csv = tmp_path / "inputs/cyp-development.csv"
    csv.parent.mkdir()
    csv.write_text("unit-only data; not biology")
    actual, reference = tmp_path / "actual", tmp_path / "reference"
    fields = [
        "contract",
        "audit",
        "split_identity",
        "models",
        "selected_model",
        "recipe",
        "source_code_sha256",
        "environment",
        "test_labels_read",
    ]
    report = {k: {} for k in fields}
    report.update(audit=dict(source_sha256=b.sha(csv)), reproduced_from_report_sha256=None)
    monkeypatch.setattr(lab, "read_run", lambda p: (p, report))
    for root in [actual, reference]:
        root.mkdir()
        for name in ["split.json", "validation_predictions.csv"]:
            (root / name).write_text("same")
        for model in ["constant", "linear", "extra_trees"]:
            (root / model).mkdir()
            b.write(root / model / "model.json", dict(unit_fixture=True))
            np.savez(root / model / "model.npz", coef=np.array([1.5]))
    b.training_check(actual, reference, tmp_path)
    np.savez(actual / "extra_trees/model.npz", coef=np.array([9.5]))
    with pytest.raises(ValueError, match="numeric arrays"):
        b.training_check(actual, reference, tmp_path)
    with pytest.raises(ValueError, match="ancestry"):
        b.training_check(reference, reference, tmp_path, parent_sha="wrong parent")


def test_reproduction_requires_successful_distinct_original(tmp_path, monkeypatch):
    public, private, out = fixture(tmp_path)
    tasks = [
        dict(id="csv-train", kind="training", output="csv-train.json"),
        dict(id="csv-reproduce", kind="reproduction", output="csv-reproduce.json"),
    ]
    key = dict(tasks={t["id"]: dict(expected="reference") for t in tasks})
    monkeypatch.setattr(b, "verified", lambda *a: (key, tasks))
    (out / "original").mkdir()
    (out / "original/report.json").write_text("original receipt")
    b.write(out / "csv-train.json", dict(run="original"))
    b.write(out / "csv-reproduce.json", dict(run="original"))
    monkeypatch.setattr(b, "training_check", lambda *a, **k: None)
    assert b.grade(public, private, out)["passed"] == 1
    (out / "csv-reproduce.json").write_text(json.dumps(dict(run="new")))
    assert b.grade(public, private, out)["passed"] == 2
    (out / "csv-train.json").unlink()
    assert b.grade(public, private, out)["passed"] == 0
