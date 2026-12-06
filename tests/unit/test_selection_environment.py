import json

import pytest
from pydantic import ValidationError

from minimol.environments.adapters import (
    make_gym_env,
    make_trl_environment_factory,
    rollout_rewards,
)
from minimol.environments.bundles import load_bundle, write_bundle
from minimol.environments.rollouts import behavioral_sft, run_policy
from minimol.environments.selection import SelectionEnv
from minimol.environments.server import create_app
from minimol.environments.types import Candidate, SelectionTask, TaskContext


def task(split="train", budget=2, steps=6, direction="maximize", baseline=0.0):
    return SelectionTask(
        task_id="fixture",
        split=split,
        domain="dna",
        context=TaskContext(assay_id="fixture"),
        candidates=tuple(Candidate(id=x, sequence="ACGT") for x in ["a", "b", "c"]),
        outcome_kind="synthetic",
        source="unit-fixture",
        source_sha256="0" * 64,
        license_status="synthetic",
        units="fixture units",
        query_budget=budget,
        step_budget=steps,
        direction=direction,
        public_baseline=baseline,
    )


def test_reset_and_unqueried_observations_do_not_depend_on_hidden_labels():
    a = SelectionEnv(task(), {"a": 1.0, "b": 2.0, "c": 445566.7788})
    b = SelectionEnv(task(), {"a": 1.0, "b": 2.0, "c": -999.0})
    assert a.reset(4) == b.reset(4)
    first = a.step({"type": "query", "candidate_id": "a"})
    assert first == b.step({"type": "query", "candidate_id": "a"})
    assert "445566.7788" not in json.dumps(first)
    first[0]["observed"]["a"] = 999.0
    assert a.trajectory()[-1]["next_observation"]["observed"]["a"] == 1.0


def test_reward_telescopes_to_submitted_outcome_and_abstention_cannot_keep_query_bonus():
    env = SelectionEnv(task(budget=3), {"a": 2.0, "b": 1.0, "c": 4.0})
    env.reset()
    rewards = [
        env.step({"type": "query", "candidate_id": "a"})[1],
        env.step({"type": "query", "candidate_id": "b"})[1],
        env.step({"type": "submit", "candidate_id": "b"})[1],
    ]
    assert sum(rewards) == pytest.approx(1.0 - 0.02)
    env.reset()
    first = env.step({"type": "query", "candidate_id": "a"})[1]
    last = env.step({"type": "abstain"})
    assert first + last[1] == pytest.approx(-0.01)
    assert last[2] and not last[3]
    with pytest.raises(RuntimeError):
        env.step({"type": "query", "candidate_id": "c"})


def test_duplicate_invalid_and_unknown_actions_consume_steps_not_extra_measurements():
    env = SelectionEnv(task(budget=3, steps=4), {"a": 1.0, "b": 2.0, "c": 3.0})
    env.reset()
    env.step({"type": "query", "candidate_id": "a"})
    duplicate = env.step({"type": "query", "candidate_id": "a"})
    assert duplicate[1] == -0.1 and duplicate[4]["error"] == "duplicate_query"
    assert duplicate[0]["query_budget_remaining"] == 2
    env.step({"type": "query", "candidate_id": "missing"})
    final = env.step({"type": "query", "candidate_id": "b", "extra": "not permitted"})
    assert final[3] and final[0]["query_budget_remaining"] == 2
    assert final[0]["step_budget_remaining"] == 0


def test_minimization_budget_exhaustion_and_negative_values_have_correct_returns():
    env = SelectionEnv(task(direction="minimize", baseline=10.0), {"a": 3.0, "b": 5.0, "c": 1.0})
    env.reset()
    x = env.step({"type": "query", "candidate_id": "a"})
    y = env.step({"type": "query", "candidate_id": "b"})
    assert x[1] + y[1] == pytest.approx(10.0 - 3.0 - 0.02)
    assert y[3] and not y[2] and y[4]["selected_id"] == "a"
    negative = SelectionEnv(task(budget=1), {"a": -2.0, "b": 9.0, "c": 10.0})
    negative.reset()
    assert negative.step({"type": "query", "candidate_id": "a"})[1] == pytest.approx(-2.01)


def test_training_split_firewall_and_public_schema_rejects_hidden_fields():
    with pytest.raises(ValueError, match="train tasks"):
        SelectionEnv(task("validation"), {"a": 1.0, "b": 2.0, "c": 3.0})
    with pytest.raises(ValidationError):
        Candidate(id="a", outcome=1.0)
    with pytest.raises(ValidationError, match="provenance"):
        Candidate(id="a", prediction=1.0)


def test_bundle_training_gate_precedes_private_file_access_and_integrity_is_checked(tmp_path):
    root = tmp_path / "development"
    write_bundle(
        root, [task("validation")], {"fixture": {"a": 1.0, "b": 2.0, "c": 3.0}}, {"test": "fixture"}
    )
    (root / "private/outcomes.json").unlink()
    with pytest.raises(ValueError, match="before reading private"):
        load_bundle(root, "training")
    training = tmp_path / "training"
    write_bundle(
        training, [task()], {"fixture": {"a": 1.0, "b": 2.0, "c": 3.0}}, {"test": "fixture"}
    )
    tasks, _, _ = load_bundle(training)
    assert len(tasks) == 1
    with (training / "public/tasks.jsonl").open("a") as output:
        output.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(training)


def test_trl_factory_is_stateless_between_resets_and_only_completed_episodes_get_return():
    factory = make_trl_environment_factory(
        {"fixture": task()}, {"fixture": {"a": 2.0, "b": 1.0, "c": 3.0}}
    )
    first, second = factory(), factory()
    initial = first.reset(task_id="fixture", seed=3)
    assert second.reset(task_id="fixture", seed=3) == initial
    first.measure("a")
    assert rollout_rewards([first]) == pytest.approx([-1.01])
    assert json.loads(second.reset(task_id="fixture"))["observed"] == {}
    first.submit("a")
    assert rollout_rewards([first]) == pytest.approx([1.99])
    first.reset(task_id="fixture", seed=3)
    assert first.reward == 0 and not first.done


def test_incomplete_generation_cannot_keep_progress_or_avoid_costs():
    public = task(budget=3).model_copy(update={"query_cost": 2.0})
    factory = make_trl_environment_factory(
        {"fixture": public}, {"fixture": {"a": 10.0, "b": 1.0, "c": 3.0}}
    )
    env = factory()
    env.reset(task_id="fixture")
    env.measure("a")
    assert rollout_rewards([env]) == pytest.approx([-3.0])
    env.abstain()
    assert rollout_rewards([env]) == pytest.approx([-2.0])


def test_manifest_cannot_omit_file_checksums(tmp_path):
    root = tmp_path / "bundle"
    write_bundle(root, [task()], {"fixture": {"a": 1.0, "b": 2.0, "c": 3.0}}, {})
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"] = {}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum both"):
        load_bundle(root)


def test_gymnasium_contract_and_seed_determinism():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    env = make_gym_env(task(), {"a": 1.0, "b": 2.0, "c": 3.0})
    check_env(env, skip_render_check=True)


def test_http_sessions_hide_labels_enforce_budget_and_are_isolated():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    client = TestClient(
        create_app(
            {"fixture": task(budget=1)},
            {"fixture": {"a": 1.0, "b": 2.0, "c": 445566.7788}},
            session_limit=2,
        )
    )
    first = client.post("/reset", json={"task_id": "fixture", "seed": 2}).json()
    second = client.post("/reset", json={"task_id": "fixture", "seed": 2}).json()
    assert first["session_id"] != second["session_id"]
    assert "445566.7788" not in json.dumps(first)
    assert client.post("/reset", json={"task_id": "fixture"}).status_code == 429
    endpoint = "/sessions/" + first["session_id"] + "/step"
    response = client.post(endpoint, json={"action": {"type": "query", "candidate_id": "a"}})
    assert response.json()["truncated"]
    assert (
        client.post(endpoint, json={"action": {"type": "query", "candidate_id": "c"}}).status_code
        == 409
    )
    assert client.delete("/sessions/" + first["session_id"]).status_code == 200


def test_rollouts_and_behavior_sft_expose_only_observed_outcomes_and_keep_roles():
    public = task(budget=1)
    env = SelectionEnv(public, {"a": 1.0, "b": 2.0, "c": 3.0})
    trajectory = run_policy(env, "random", 11)
    exported = behavioral_sft(public, trajectory, "random")
    assert not exported["expert_demonstration"] and exported["split"] == "train"
    assert [m["role"] for m in exported["messages"]] == ["system", "user", "assistant", "tool"]
    assert len(trajectory[0]["next_observation"]["observed"]) == 1
    with pytest.raises(ValueError, match="train-only"):
        behavioral_sft(task("validation"), trajectory, "random")
