import copy
import importlib.util
import json

import numpy as np
import pytest
import torch
from torch import nn

from minimol.models.activation_lowrank import Moments, decompose
from minimol.training.lowrank_output_search import (
    output_rank_search,
    pareto_options,
    repair_indices,
)


def test_disjoint_probe_is_never_accidentally_used_in_wide_repair():
    parts = repair_indices(np.arange(36864))
    assert {k: len(v) for k, v in parts.items()} == {
        "calibration": 2048,
        "repair": 8192,
        "probe": 2048,
        "wide": 32768,
    }
    for key in ["calibration", "probe"]:
        assert not set(parts[key]) & set(parts["wide"])
    assert set(parts["repair"]) <= set(parts["wide"])
    assert len(np.unique(parts["wide"])) == 32768
    with pytest.raises(ValueError, match="sufficient"):
        repair_indices(np.arange(100))


def test_pareto_pruning_preserves_dense_cost_and_removes_nonmonotone_options():
    options = [
        {"rank": 8, "parameters": 20, "relative_error": 0.3},
        {"rank": 16, "parameters": 40, "relative_error": 0.4},
        {"rank": 24, "parameters": 60, "relative_error": 0.1},
        {"rank": None, "parameters": 100, "relative_error": 0.0},
    ]
    assert [p["rank"] for p in pareto_options(options)] == [8, 24, None]
    with pytest.raises(ValueError, match="finite"):
        pareto_options([dict(options[-1], relative_error=float("nan"))])


def test_output_sensitivity_changes_rank_priorities_and_restores_original_modules():
    torch.manual_seed(4)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.important = nn.Linear(32, 32)
            self.negligible = copy.deepcopy(self.important)

        def forward(self, x):
            return self.important(x) + 0.001 * self.negligible(x)

    model = Model().eval()
    x = torch.randn(100, 32)
    stats = Moments(32, "cpu")
    stats.add(x)
    spectra = {name: decompose(layer, stats) for name, layer in model.named_children()}
    originals = dict(model.named_children())
    before = copy.deepcopy(model.state_dict())
    choices, count, curves = output_rank_search(
        model,
        spectra,
        lambda m: m(x),
        model(x).detach(),
        sum(p.numel() for p in model.parameters()),
        1632,
    )
    # Extra budget goes to the layer that actually matters at the output.
    assert choices["important"]["rank"] is None
    assert choices["negligible"]["rank"] == 8
    assert count == 1600
    assert (
        curves["important"][0]["relative_error"]
        > curves["negligible"][0]["relative_error"] * 100000
    )
    assert all(model.get_submodule(name) is layer for name, layer in originals.items())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_failure_restores_exact_original_layer_and_does_not_leave_partial_compression():
    model = nn.Sequential(nn.Linear(32, 32))
    layer = model[0]
    stats = Moments(32, "cpu")
    stats.add(torch.randn(40, 32))

    def fail(unused):
        raise RuntimeError("evaluation interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        output_rank_search(
            model, {"0": decompose(layer, stats)}, fail, torch.zeros(40, 32), 1056, 800
        )
    assert model[0] is layer


def test_export_report_packs_all_references_and_reloaded_predictions(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "improvements", "scripts/run_reg_lowrank_improvements.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    from minimol.data.normalize import LabelScaler
    from minimol.tracking import sha256_file

    y = np.array([[-0.1, 0.1, 0.2], [0.7, 0.8, 0.9], [2.0, 2.1, 2.3], [-0.2, 0.1, 0.2]])
    hashes = np.array(["a", "b", "c", "d"])
    groups = np.arange(4)
    ref = tmp_path / "validation_predictions.npz"
    np.savez(ref, y=y, mu=y + 0.2, malinois=y + 0.2, sequence_hash=hashes, locus_group=groups)
    checkpoint = tmp_path / "anchor.pt"
    checkpoint.write_bytes(b"anchor")
    folder = tmp_path / "arm"
    folder.mkdir()
    (folder / "repair_progress.json").write_text("{}")
    model = nn.Linear(3, 3)
    model.parameter_count = 12
    monkeypatch.setattr(
        runner,
        "predict",
        lambda *a: (torch.from_numpy(y + 0.1).float(), None, torch.from_numpy(y).float(), None),
    )
    monkeypatch.setattr(runner, "ci_delta", lambda *a: [-0.11, -0.09])
    config = {
        "teacher_manifest": str(checkpoint),
        "batch_size": 128,
        "teacher_validation": str(ref),
        "compact_validation": str(ref),
        "malinois_validation": str(ref),
    }
    result = runner.finish_candidate(
        model,
        [],
        {"status": "COMPLETED"},
        folder,
        config,
        {"validation": {"y": y, "sequence_hash": hashes, "locus_group": groups}},
        LabelScaler().fit(y, np.ones_like(y, bool)),
        {"checkpoint": str(checkpoint)},
        {"name": "test"},
    )
    assert result["status"] == "IMPROVED_RESEARCH_CANDIDATE"
    assert set(result["references"]) == {"anchor", "teacher", "compact", "malinois"}
    assert result["test_opened"] is False
    assert json.loads((folder / "report.json").read_text())["parameters"] == 12
    for name, digest in result["output_hashes"].items():
        assert sha256_file(name) == digest
