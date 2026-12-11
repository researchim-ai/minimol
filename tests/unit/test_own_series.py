"""Own-series identity, native routing, metadata-only inspection and inference replay."""

import copy
import json

import pytest

from minimol import own_series as series


@pytest.fixture
def registry(tmp_path):
    value = json.loads(series.DEFAULT_REGISTRY.read_text())
    (tmp_path / "registry.json").write_text(json.dumps(value))
    return tmp_path, value


def test_catalog_counts_and_shared_weights_are_explicit(registry):
    root, _ = registry
    result = series.list_profiles(root)
    assert (result["families"], result["tasks"], result["inference_profiles"]) == (3, 9, 18)
    assert result["carbon_required"] is False
    assert not any(p["local_manifest_present"] for p in result["profiles"])
    human = next(p for p in result["profiles"] if p["id"] == "stability-human-single")
    mouse = next(p for p in result["profiles"] if p["id"] == "stability-mouse-single")
    assert human["bundle"] == mouse["bundle"]
    assert human["active_parameters"] == 24762


@pytest.mark.parametrize(
    "field,value",
    [("single", False), ("context", "saluki_mouse_pc1"), ("family", "cyp"), ("task_id", "wrong")],
)
def test_registry_rejects_mislabeled_profile(registry, field, value):
    root, r = registry
    r["profiles"][0][field] = value
    (root / "registry.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="mode|endpoint"):
        series.registry(root)


def test_profile_counts_and_relative_paths_fail_closed(registry):
    root, r = registry
    with pytest.raises(ValueError, match="unknown"):
        series.selected(root, "not-a-model")
    r["profiles"].append(copy.deepcopy(r["profiles"][0]))
    (root / "registry.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="eighteen"):
        series.registry(root)
    with pytest.raises(ValueError, match="relative"):
        series.local(root, "../outside")
    target = root / "payload"
    target.write_text("data")
    (root / "link").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        series.local(root, "link")


def test_prediction_replay_checks_metadata_order_and_scalars():
    expected = [dict(probability=0.3, endpoint="cyp", valid_structure=True, fallback=None)]
    assert series.replay(expected, expected) == 0
    for a in [
        [dict(expected[0], probability=0.9)],
        [dict(expected[0], probability=float("nan"))],
        [dict(expected[0], probability=True)],
        [dict(expected[0], valid_structure=False)],
        [],
    ]:
        with pytest.raises(ValueError):
            series.replay(a, expected)


def test_endpoint_checked_before_native_call(registry, monkeypatch):
    root, r = registry
    profile = next(p for p in r["profiles"] if p["family"] == "cyp")

    def inspect(*args):
        return dict(
            profile=profile,
            bundle="unused",
            active_parameters=207217,
            model_count=1,
            native_contract={"manifest_sha256": "pinned"},
        )

    monkeypatch.setattr(series, "inspect", inspect)
    with pytest.raises(ValueError, match="endpoint"):
        series.predict(root, profile["id"], dict(endpoint="wrong", smiles=["CCO"]))
    profile = next(p for p in r["profiles"] if p["id"] == "stability-human-single")
    with pytest.raises(ValueError, match="context"):
        series.predict(root, profile["id"], dict(context="saluki_mouse_pc1", records=[]))


def test_run_manifest_rejects_extra_missing_or_changed_payload(registry, monkeypatch):
    root, _ = registry
    monkeypatch.setattr(series, "checked_family", lambda *args: None)
    manifest = dict(
        schema="minimol_own_series_package_v1",
        files={"registry.json": series.sha(root / "registry.json")},
    )
    (root / "manifest.json").write_text(json.dumps(manifest))
    assert series.verify(root)["stored_parameters"] == 3866091
    extra = root / "extra.txt"
    extra.write_text("unexpected")
    with pytest.raises(ValueError, match="unexpected"):
        series.verify(root)
    extra.unlink()
    (root / "registry.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        series.verify(root)


def test_examples_keep_failure_receipt_and_do_not_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "package"
    root.mkdir()
    (root / "examples").mkdir()
    name = "mrna-single"
    (root / "examples" / f"{name}.input.json").write_text("{}")
    (root / "examples" / f"{name}.reference.json").write_text('[{"prediction":1,"units":"MRL"}]')
    monkeypatch.setattr(series, "verify", lambda *args: None)
    monkeypatch.setattr(series, "registry", lambda *args: dict(profiles=[dict(id=name)]))
    monkeypatch.setattr(
        series, "predict", lambda *args: dict(predictions=[dict(prediction=2, units="MRL")])
    )
    out = tmp_path / "results"
    with pytest.raises(ValueError, match="replay"):
        series.examples(root, out)
    assert json.loads((out / "status.json").read_text())["status"] == "FAILED"
    assert not (out / "report.json").exists()
    with pytest.raises(FileExistsError):
        series.examples(root, out)


def test_lab_dispatch_lists_own_models_without_weights(registry, capsys):
    from minimol.lab import main

    root, _ = registry
    assert main(["series", "list", "--root", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["carbon_required"] is False
