import json

import numpy as np
import pytest

from minimol import research_rna_stability_assessment as assessment


def test_joint_group_bootstrap_respects_per_context_scales_and_fixed_pair():
    tasks = np.repeat([0, 1], 200)
    groups = np.tile(np.arange(200), 2)
    y = np.arange(400, dtype=float)
    result = assessment.score(
        y, dict(ensemble=y + 1.0, reference=y + 2.0), tasks, groups, [1.0, 2.0]
    )
    assert result["joint_groups"] == 200
    assert result["macro_standardized_mae"]["candidate"] == 0.75
    assert result["macro_standardized_mae"]["reference"] == 1.5
    assert result["primary_delta_ci95"] == [-0.75, -0.75]
    assert result["per_context_delta_ci97_5"]["0"] == [-1.0, -1.0]
    assert result["primary_quality_gate_pass"]
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="insufficient"):
        assessment.score(
            y, dict(ensemble=y, reference=y + 1), tasks, np.zeros(400, int), [1.0, 2.0]
        )


def test_assessment_rejects_modified_predictions_before_any_float_view(tmp_path, monkeypatch):
    monkeypatch.setattr(assessment, "protocol", lambda _: ({}, None))
    root = tmp_path / "predictions"
    root.mkdir()
    (root / "predictions.npz").write_bytes(b"corrupt")
    (root / "report.json").write_text(json.dumps(dict(files={"predictions.npz": "wrong"})))

    def forbidden(*args, **kwargs):
        pytest.fail("no target access before receipt check")

    monkeypatch.setattr(assessment.study.sealed, "select_float", forbidden)
    with pytest.raises(ValueError, match="run file changed"):
        assessment.assess(tmp_path / "missing-config", root, tmp_path / "out")
    assert not (tmp_path / "out").exists()
