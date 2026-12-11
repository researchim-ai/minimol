import json

import pytest

from minimol import megascale_evaluated as evaluated
from minimol.stability_runtime import sha


@pytest.fixture
def package(tmp_path, monkeypatch):
    import minimol.megascale_candidate

    (tmp_path / "quality.json").write_text(json.dumps(dict(new_test_now_consumed=True)))
    (tmp_path / "verification.json").write_text(json.dumps(dict(status="PASS")))
    (tmp_path / "package.json").write_text(
        json.dumps(
            dict(
                schema="minimol_megascale_evaluated_v1",
                id="test-model",
                runtime_sha256=sha(evaluated.__file__),
                assessment_sha256=sha(tmp_path / "quality.json"),
                status="EVALUATED_RESEARCH_CANDIDATE",
                quality_scope="limited study scope",
            )
        )
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(files={p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}))
    )
    monkeypatch.setattr(
        minimol.megascale_candidate,
        "predict",
        lambda root, rows: [
            dict(id=r["id"], stability_score=2.5, new_test_assessed=False) for r in rows
        ],
    )
    return tmp_path


def test_current_quality_overlay_preserves_numerical_score(package):
    result = evaluated.predict(package, [dict(id="x")])[0]
    assert result["stability_score"] == 2.5
    assert result["new_test_assessed"] and result["new_test_now_consumed"]
    assert result["quality_scope"] == "limited study scope"


def test_changed_test_receipt_refused(package):
    (package / "quality.json").write_text("{}")
    with pytest.raises(ValueError, match="payload changed"):
        evaluated.predict(package, [dict(id="x")])


def test_linear_profile_uses_evaluated_base_without_neural_prediction(package, monkeypatch):
    import numpy as np

    import minimol.megascale_candidate as candidate

    directory = package / "model"
    directory.mkdir()
    np.savez(
        directory / "ridge.npz",
        coefficient=np.zeros(601),
        intercept=np.asarray(5),
        mean=np.zeros(601),
        scale=np.ones(601),
    )
    monkeypatch.setattr(
        candidate, "load", lambda path: (directory, dict(units="raw ddG regression score"), {})
    )

    def forbidden(*args):
        raise AssertionError("linear profile must not invoke neural predictor")

    monkeypatch.setattr(candidate, "predict", forbidden)
    result = evaluated.predict(
        package, [dict(id="x", reference="A" * 40, variant="V" + "A" * 39)], "ridge"
    )[0]
    assert result["stability_score"] == 5 and result["parameters"] == 602
    assert result["profile"] == "ridge" and result["new_test_now_consumed"]
