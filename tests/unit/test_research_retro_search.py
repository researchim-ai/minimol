import numpy as np
import pytest

from minimol import research_retro_search as search
from minimol import research_retro_tools as tools


def task(**kwargs):
    p = dict(
        schema_version="retro-task-v2",
        task_id="unit",
        parent_id="p",
        variant="standard",
        split="validation",
        stock_id="paroutes-archive-leaves",
        target_smiles="CCO",
        max_depth=3,
        min_routes=1,
        max_routes=2,
        constraints=dict(excluded_stock=[], forbidden_classes=[]),
    )
    return p | kwargs


def score(arrays):
    return np.where(arrays[-1], arrays[3][:, 6], -np.inf)


def test_fully_closed_route_is_revalidated_and_counts_template_budget():
    p = tools.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"CC", "O"})
    r = search.solve(p, task(), score)
    assert r["solved"] and r["template_calls"] == 1 and r["verification_template_calls"] == 1
    assert r["verdict"]["reference_answers_used"] is False


def test_partial_route_never_counts_as_solved_and_constraints_apply():
    p = tools.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"O"})
    r = search.solve(p, task(), score)
    assert not r["solved"] and r["template_calls"] <= 128 and r["expanded_nodes"] <= 32
    p = tools.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"CC", "O"})
    r = search.solve(p, task(constraints=dict(excluded_stock=["CC"], forbidden_classes=[])), score)
    assert not r["solved"]
    assert not search.solve(p, task(target_smiles="C[C@H](O)N"), score)["supported_task"]


def test_longest_dag_depth_and_cycle_checks():
    t = tools.public_task(task(max_depth=2))
    steps = [dict(product="CCO", reactants=["CC", "O"]), dict(product="CC", reactants=["C", "C"])]
    frontier, depth = search.frontier(t, steps, {"C", "O"})
    assert not frontier and depth["C"] == 2
    steps[1]["reactants"] = ["CCO"]
    with pytest.raises(ValueError, match="cyclic"):
        search.frontier(t, steps, {"C", "O"})


def test_increasing_budget_silently_is_rejected():
    p = tools.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"CC", "O"})
    with pytest.raises(ValueError, match="bounded"):
        search.solve(p, task(), score, budget=search.BUDGET | dict(template_calls=129))


def test_ensemble_iterates_fixed_models_not_dictionary_keys(monkeypatch):
    monkeypatch.setattr(search.train, "infer", lambda model, arrays: np.full((1, 16), float(model)))
    loaded = {11: 1.0, 29: 2.0, 47: 3.0, "linear11": 7.0}
    p = tools.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"CC", "O"})
    arrays = tools.state_features(p, task(), "CCO", p.propose("CCO")["options"])
    assert np.all(search.policy("ensemble", loaded)(arrays) == 2.0)
    assert np.all(search.policy("linear11", loaded)(arrays) == 7.0)
