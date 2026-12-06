import json

import numpy as np
import pytest
import torch

from minimol import research
from minimol import research_b3db_data as data
from minimol.research_b3db_assessment import clustered_auc_delta
from minimol.research_b3db_screen import Model, batch, loss, representation
from minimol.tracking import sha256_file


def test_family_links_stereochemistry_scaffold_and_cid():
    rows = [dict(structure=data.structure(s), CID=cid) for s, cid in [
        ("C[C@H](O)F", "1"), ("C[C@@H](O)F", "2"),
        ("c1ccccc1O", "3.0|"), ("c1ccccc1N", "4"), ("CCO", "3")]]
    families = data.build_families(rows)
    assert families.root(rows[0]["structure"][0]) == families.root(rows[1]["structure"][0])
    assert families.root(rows[2]["structure"][0]) == families.root(rows[4]["structure"][0])
    assert families.root(rows[3]["structure"][0]) == families.root(rows[4]["structure"][0])
    assert families.root(rows[0]["structure"][0]) != families.root(rows[4]["structure"][0])


def test_role_never_admits_nonfresh_or_external_holdout():
    for i in range(1000):
        family = str(i)
        assert data.role_for(family, False, False, 11) != "holdout"
        assert data.role_for(family, True, True, 11) == "external_reserved"


def test_development_load_does_not_open_holdout_and_detects_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts" / "data"
    root.mkdir(parents=True)
    pins = {}
    for role in ["train", "validation"]:
        for suffix, values in [("inputs", dict(smiles=["CCO"], entity_id=["a"])),
                               ("labels", dict(y=[[1., np.nan]], entity_id=["a"]))]:
            path = root / f"{role}_{suffix}.npz"
            np.savez(path, **values)
            pins[path.name] = sha256_file(path)
    (root / "report.json").write_text(json.dumps(dict(schema="minimol_b3db_shared_data_v1",
                                                     status="READY_TEST", files=pins)))
    _, parts = data.load("artifacts/data")
    assert set(parts) == {"train", "validation"}
    (root / "train_labels.npz").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        data.load("artifacts/data")


def test_masked_loss_ignores_missing_targets_and_has_finite_gradients():
    prediction = torch.tensor([[.2, .5], [-.3, .7]], requires_grad=True)
    targets = torch.tensor([[1., float("nan")], [float("nan"), 1.]])
    result = loss(prediction, targets)
    result.backward()
    assert torch.isfinite(result)
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[0, 1] == prediction.grad[1, 0] == 0


@pytest.mark.parametrize("family", ["count_mlp", "stereo_dmpnn"])
def test_model_batch_permutation_equivariance(family):
    torch.manual_seed(11)
    model = Model(family, "small").eval()
    x, graphs = representation(["CCO", "c1ccccc1"])
    with torch.no_grad():
        a = batch(model, x, graphs, [0, 1], "cpu")
        b = batch(model, x, graphs, [1, 0], "cpu")
    torch.testing.assert_close(a, b.flip(0), atol=1e-5, rtol=1e-5)
    assert sum(p.numel() for p in model.parameters()) < 1_500_000


def test_paired_cluster_bootstrap_preserves_identical_predictions():
    y = np.array([0, 1, 0, 1, 0, 1.])
    p = np.array([.1, .9, .3, .7, .2, .8])
    result = clustered_auc_delta(y, p, p, np.array(["a", "a", "b", "b", "c", "c"]), repeats=30)
    assert result["delta"] == 0
    assert result["ci95"] == [0, 0]
    assert result["valid_replicates"] == 30


def test_extended_runner_budget_is_only_for_bounded_screen(tmp_path):
    with pytest.raises(ValueError, match="only the bounded B3DB screen"):
        research.prepare(dict(operation="data.list", wall_seconds=301), tmp_path / "run")
    assert research.TOOLS["b3db.predict"]["required"] == {"bundle": None, "input": "--input"}
    for operation in ["b3db.screen", "b3db.confirm"]:
        assert research.TOOLS[operation]["optional"]["device"] == "--device"
