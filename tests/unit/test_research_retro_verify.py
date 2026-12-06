import pytest
from pydantic import ValidationError

from minimol import research_retro_verify as retro


def task(**kwargs):
    p = dict(
        schema_version="retro-task-v2",
        task_id="unit",
        parent_id="p",
        variant="standard",
        split="train",
        stock_id="paroutes-archive-leaves",
        target_smiles="CCO",
        max_depth=3,
        min_routes=1,
        max_routes=2,
        constraints=dict(excluded_stock=[], forbidden_classes=[]),
    )
    return p | kwargs


def test_exact_corpus_closure_and_no_hidden_reference_needed():
    evidence = retro.Evidence({"C", "O"}, {("CCO", ("C", "O")): {"unit"}})
    submission = dict(routes=[dict(steps=[dict(product="CCO", reactants=["O", "C"])])])
    r = retro.verify(task(), submission, evidence)
    assert r["solved"] and not r["reference_answers_used"]
    assert r["routes"][0]["reaction_depth"] == 1
    assert not retro.verify(
        task(max_depth=1, constraints=dict(excluded_stock=["O"], forbidden_classes=[])),
        submission,
        evidence,
    )["solved"]
    assert not retro.verify(
        task(constraints=dict(excluded_stock=[], forbidden_classes=["unit"])), submission, evidence
    )["solved"]
    assert not retro.verify(task(), dict(routes=submission["routes"] * 2), evidence)["solved"]


def test_partial_frontier_unsupported_steps_and_unreachable_extras():
    evidence = retro.Evidence({"C"}, {("CCO", ("CC", "O")): {"unit"}, ("O", ("C",)): {"unit"}})
    r = dict(routes=[dict(steps=[dict(product="CCO", reactants=["CC", "O"])])])
    assert not retro.verify(task(), r, evidence)["solved"]
    r["routes"][0]["steps"] = [dict(product="CCO", reactants=["C"])]
    assert not retro.verify(task(), r, evidence)["solved"]
    evidence = retro.Evidence({"C", "O"}, {("CCO", ("C", "O")): {"unit"}, ("N", ("C",)): {"unit"}})
    r["routes"][0]["steps"] = [
        dict(product="CCO", reactants=["C", "O"]),
        dict(product="N", reactants=["C"]),
    ]
    assert "unreachable extra steps" in retro.verify(task(), r, evidence)["routes"][0]["reasons"]


def test_cycles_depth_and_stereo_are_not_silently_accepted():
    evidence = retro.Evidence({"C"}, {("CCO", ("CC",)): {"unit"}, ("CC", ("CCO",)): {"unit"}})
    r = dict(
        routes=[
            dict(
                steps=[dict(product="CCO", reactants=["CC"]), dict(product="CC", reactants=["CCO"])]
            )
        ]
    )
    assert not retro.verify(task(), r, evidence)["solved"]
    evidence = retro.Evidence({"C"}, {("CCO", ("CC",)): {"unit"}, ("CC", ("C",)): {"unit"}})
    r["routes"][0]["steps"][1] = dict(product="CC", reactants=["C"])
    assert not retro.verify(task(max_depth=1), r, evidence)["solved"]
    assert retro.verify(task(max_depth=2), r, evidence)["solved"]
    with pytest.raises(ValueError, match="stereo"):
        retro.canonical("C[C@H](O)N")
    with pytest.raises(ValidationError):
        retro.verify(task(reference_routes=[]), r, evidence)


def test_reused_dag_subtrees_are_memoized_without_losing_closure():
    evidence = retro.Evidence(
        {"C"}, {("CCO", ("CC", "CC")): {"unit"}, ("CC", ("C", "C")): {"unit"}}
    )
    r = dict(
        routes=[
            dict(
                steps=[
                    dict(product="CCO", reactants=["CC", "CC"]),
                    dict(product="CC", reactants=["C", "C"]),
                ]
            )
        ]
    )
    verdict = retro.verify(task(max_depth=2), r, evidence)
    assert verdict["solved"] and verdict["routes"][0]["leaves"] == 1


def test_terminal_budget_prevents_adaptive_hidden_library_queries(tmp_path, monkeypatch):
    from minimol import research_retro_terminal as terminal
    from minimol.hub import core as hub

    monkeypatch.setattr(hub, "WORKSPACE", tmp_path)
    source = tmp_path / "data/raw/source"
    source.mkdir(parents=True)
    hub.write_json(
        source / "report.json",
        dict(schema="minimol_retro_runtime_source_v2", private_evaluation_acquired=False),
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    task_path = artifacts / "task.json"
    submission = artifacts / "submission.json"
    hub.write_json(task_path, task())
    hub.write_json(
        submission, dict(routes=[dict(steps=[dict(product="CCO", reactants=["C", "O"])])])
    )
    monkeypatch.setattr(
        retro.Evidence,
        "load",
        classmethod(lambda cls, path: retro.Evidence({"C", "O"}, {("CCO", ("C", "O")): {"unit"}})),
    )
    first = terminal.terminal(source, task_path, submission, artifacts / "verdict1.json")
    assert (
        first["solved"]
        and terminal.terminal(source, task_path, submission, artifacts / "verdict2.json") == first
    )
    hub.write_json(submission, dict(routes=[]))
    with pytest.raises(ValueError, match="budget spent"):
        terminal.terminal(source, task_path, submission, artifacts / "verdict3.json")
    hub.write_json(task_path, task(split="test"))
    with pytest.raises(ValueError, match="TRAIN tasks only"):
        terminal.terminal(source, task_path, submission, artifacts / "test_verdict.json")
