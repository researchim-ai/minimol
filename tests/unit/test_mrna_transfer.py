import json

import numpy as np
import pytest

from minimol import research_mrna_transfer as transfer


def test_shared_regions_form_transitive_components_not_independent_rows():
    records = [
        dict(utr5="AAA", cds="ATG", utr3=""),
        dict(utr5="AAA", cds="CCC", utr3=""),
        dict(utr5="GGG", cds="CCC", utr3=""),
        dict(utr5="", cds="TTT", utr3="AAA"),
        dict(utr5="", cds="ACA", utr3=""),
    ]
    groups = transfer.components(records)
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups)) == 3  # empty regions and cross-role identities do not connect


def test_rank_gain_does_not_hide_assay_scale_shift_or_claim_independence():
    y = np.arange(10, dtype=float)
    values = {k: y + 100 for k in transfer.METHODS}
    values["constant"] = np.full(10, 4.5)
    result = transfer.metrics(y, values, np.zeros(10, dtype=int))
    assert result["scores"]["ensemble"]["spearman"] == pytest.approx(1.0)
    assert result["scores"]["ensemble"]["raw_mae"] == 100
    assert result["scores"]["constant"]["spearman"] is None
    assert result["groups"] == 1
    assert result["confidence_intervals"] is None
    assert not result["cross_study_quality_confirmed"]
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        transfer.metrics(y, {"ensemble": y}, np.arange(10))


def test_assessment_checks_receipt_before_any_target_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "protocol", lambda _: {})
    config = tmp_path / "protocol.json"
    config.write_text("{}")
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "predictions.npz").write_bytes(b"mutated")
    (predictions / "report.json").write_text(
        json.dumps(
            {
                "files": {"predictions.npz": "incorrect"},
            }
        )
    )

    def forbidden(*args, **kwargs):
        pytest.fail("no target decode permitted before receipt verification")

    monkeypatch.setattr(transfer.sealed, "float32_bits", forbidden)
    with pytest.raises(ValueError, match="run file changed"):
        transfer.assess(config, predictions, tmp_path / "assessment")
    assert not (tmp_path / "assessment").exists()
