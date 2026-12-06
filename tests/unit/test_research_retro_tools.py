import numpy as np
import pytest
from pydantic import ValidationError

from minimol import research_retro_tools as tool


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


def fixture_tool():
    return tool.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"CC", "O"})


def test_visible_template_proposal_bounds_and_independent_revalidation():
    p = fixture_tool()
    result = p.propose("CCO")
    assert result["template_calls"] == 1 and len(result["options"]) == 1
    o = result["options"][0]
    assert o["reactants"] == ["CC", "O"] and p.confirms("CCO", o["reactants"], o["template_id"])
    steps = [dict(product="CCO", reactants=o["reactants"], template_id=o["template_id"])]
    assert tool.verify_route(p, task(), steps)["solved"]
    steps[0]["reactants"] = ["C", "O"]
    assert not tool.verify_route(p, task(), steps)["solved"]
    with pytest.raises(ValueError, match="bounded"):
        p.propose("CCO", 25)


def test_private_route_or_difficulty_cannot_enter_planner_contract():
    with pytest.raises(ValidationError):
        tool.public_task(task(reference_routes=[]))
    with pytest.raises(ValidationError):
        tool.public_task(task(difficulty={"min_depth": 1}))
    with pytest.raises(ValueError, match="standard"):
        tool.public_task(task(variant="forbidden_class"))
    p = fixture_tool()
    assert not hasattr(p, "corpus") and not hasattr(p, "private_routes")


def test_features_use_public_depth_and_visible_options_only():
    p = fixture_tool()
    options = p.propose("CCO")["options"]
    x, xf, c, f, mask = tool.state_features(p, task(), "CCO", options, depth=0)
    assert (
        x.shape == (2048,) and xf.shape == (16, 2048) and c.shape == (16,) and f.shape == (16, 16)
    )
    assert mask.sum() == 1 and f[0, 5] == 1 and np.isfinite(f).all()
    p = tool.Proposer({"[C:1]-[O:2]>>[C:1].[O:2]": 10}, {"O"})
    assert not tool.state_features(p, task(max_depth=1), "CCO", p.propose("CCO")["options"])[
        4
    ].any()
