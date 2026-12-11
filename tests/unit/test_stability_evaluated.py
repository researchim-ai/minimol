import json

import pytest

from minimol import stability_evaluated as evaluated
from minimol.agent_rna import sha


@pytest.fixture
def package(tmp_path, monkeypatch):
    import minimol.stability_router

    (tmp_path / "quality.json").write_text(json.dumps(dict(test_now_consumed=True)))
    (tmp_path / "verification.json").write_text(json.dumps(dict(status="PASS")))
    (tmp_path / "package.json").write_text(
        json.dumps(
            dict(
                schema="minimol_stability_evaluated_v1",
                runtime_sha256=sha(evaluated.__file__),
                assessment_sha256=sha(tmp_path / "quality.json"),
                id="test-model",
                limitation="limited scope",
            )
        )
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(files={p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}))
    )

    def frozen(root, rows):
        return [dict(id=r["id"], stability_score=2.5, test_assessed=False) for r in rows]

    monkeypatch.setattr(minimol.stability_router, "predict", frozen)
    return tmp_path


def test_quality_receipt_updates_lifecycle_without_changing_score(package):
    result = evaluated.predict(package, [dict(id="x")])[0]
    assert result["stability_score"] == 2.5
    assert result["test_assessed"] and result["test_now_consumed"]
    assert result["model_id"] == "test-model"
    assert result["quality_scope"] == "limited scope"


def test_changed_quality_refused(package):
    (package / "quality.json").write_text("{}")
    with pytest.raises(ValueError, match="payload changed"):
        evaluated.predict(package, [dict(id="x")])
