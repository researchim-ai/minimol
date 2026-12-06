import numpy as np
import pytest
import torch

from minimol import research_cell_vlm as cell


def test_text_vocabulary_and_image_contract():
    codes, lengths = cell.text_codes(cell.PROMPTS)
    assert codes.shape[0] == 8 and (lengths > 0).all()
    assert all(codes[i, int(n) :].eq(0).all() for i, n in enumerate(lengths))
    with pytest.raises(ValueError, match="open vocabulary"):
        cell.text_codes(["what disease does this person have"])
    with pytest.raises(ValueError, match="uint8"):
        cell.image_array(np.zeros((1, 28, 28, 3), np.float32))


def test_trainable_image_and_text_encoders_full_parameter_counts():
    torch.set_num_threads(2)
    model = cell.CellModel()
    loss = torch.nn.functional.cross_entropy(model(torch.rand(8, 3, 28, 28)), torch.arange(8))
    loss.backward()
    assert model.visual.layers[0].weight.grad.abs().sum() > 0
    assert model.embedding.weight.grad.abs().sum() > 0
    assert model.text.weight_ih_l0.grad.abs().sum() > 0
    assert sum(p.numel() for p in model.parameters()) == 99409
    assert sum(p.numel() for p in cell.CellModel("vision_only").parameters()) == 81896


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    from minimol.hub import core
    from minimol.tracking import sha256_file

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rng = np.random.default_rng(11)
    for role in ["train", "validation", "test"]:
        x = rng.integers(0, 256, (16, 28, 28, 3), dtype=np.uint8)
        y = np.arange(16) % 8
        if role == "test":
            np.savez_compressed(root / "test_inputs.npz", images=x)
            np.savez_compressed(root / "test_labels.npz", labels=y)
        else:
            np.savez_compressed(root / f"{role}.npz", images=x, labels=y)
    core.write_json(
        root / "report.json",
        dict(
            schema="minimol_cell_vlm_data_v1",
            classes=cell.CLASSES,
            prompts=cell.PROMPTS,
            scope="synthetic unit fixture only",
            counts={},
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )
    configs = tmp_path / "configs"
    configs.mkdir()
    path = configs / "protocol.json"
    core.write_json(
        path,
        dict(
            schema="minimol_cell_vlm_protocol_v1",
            data=str(root),
            data_report_sha256=sha256_file(root / "report.json"),
            seeds=cell.SEEDS,
            epochs=30,
            batch=256,
            lr=0.001,
            weight_decay=0.001,
            patience=8,
            min_epochs=15,
            selection="validation_nll",
            ensemble="fixed mean probabilities",
            weights=[1 / 3] * 3,
            validation_gate="all image_text seeds accuracy above TRAIN majority",
        ),
    )
    return tmp_path, root, path


def test_training_native_inference_and_integrity_never_open_test(dataset, monkeypatch):
    from pathlib import Path

    tmp, root, path = dataset
    original = np.load

    def guarded(p, *a, **kw):
        assert not Path(p).name.startswith("test_")
        return original(p, *a, **kw)

    monkeypatch.setattr(np, "load", guarded)
    run = tmp / "artifacts/model"
    r = cell.train(path, run, seconds=2)
    assert r["parameters"] == 99409 and not r["test_labels_read"]
    image = np.full((28, 28, 3), 128, np.uint8).tolist()
    result = cell.predict(
        run, [dict(image=image, text=cell.PROMPTS[0]), dict(image=image, text=cell.PROMPTS[1])]
    )
    assert result[0]["probabilities"] == result[1]["probabilities"]
    assert result[0]["query_probability"] == result[0]["probabilities"][cell.CLASSES[0]]
    with pytest.raises(ValueError, match="prompt"):
        cell.predict(run, [dict(image=image, text="unknown")])
    (run / "model.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="identity changed"):
        cell.runtime(run)


def test_spiky_per_image_nll_matches_cached_aggregate():
    from minimol import research_cell_vlm_checks as checks

    y = np.arange(8)
    p = np.full((8, 8), 1e-12, dtype=np.float32)
    p[np.arange(8), (y + 1) % 8] = 1.0
    p /= p.sum(1, keepdims=True)
    losses = checks.per_image_nll(y, p)
    assert losses.mean() == pytest.approx(cell.metrics(y, p)["nll"], abs=1e-6)
    assert losses.max() < 17.0  # float32 clipping,not epsilon1e-12 ->27.6


def test_image_source_catalog_extension_keeps_generic_assembly_blocked():
    from minimol.hub.core import Source, require_usable

    s = Source(
        id="medmnist.blood28",
        domain="image_text",
        title="unit",
        url="https://example.com/data",
        citation="unit",
        version="v1",
        license="CC-BY-4.0",
        decision="LOCAL_USE",
        license_evidence="unit",
        adapter="metadata_only",
        kind="multiclass",
    )
    with pytest.raises(ValueError, match="task-specific"):
        require_usable(s)


def test_fixed_cell_ensemble_and_assessment_keeps_test_closed_until_predictions(
    dataset, monkeypatch
):
    from pathlib import Path

    from minimol import research_cell_vlm_eval as evaluation
    from minimol.hub.core import write_json
    from minimol.tracking import sha256_file

    tmp, root, protocol = dataset
    plan = dict(schema="minimol_cell_vlm_assessment_plan_v1", protocol=str(protocol))
    for kind in ["image_text", "vision_only"]:
        items = []
        for seed in cell.SEEDS:
            run = tmp / f"artifacts/{kind}{seed}"
            cell.train(protocol, run, seed=seed, kind=kind, seconds=1)
            items.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
        plan[kind] = items
    ensemble_plan = tmp / "configs/ensemble.json"
    write_json(
        ensemble_plan,
        dict(
            schema="minimol_cell_vlm_ensemble_plan_v1",
            kind="image_text",
            protocol=str(protocol),
            members=plan["image_text"],
            weights=[1 / 3] * 3,
        ),
    )
    result = evaluation.build(ensemble_plan, tmp / "artifacts/ensemble")
    assert result["parameters"] == 298227
    assessment_plan = tmp / "configs/assessment.json"
    write_json(assessment_plan, plan)
    original_members = evaluation.members

    def controlled_members(items, kind):
        values = original_members(items, kind)
        for _, r in values:
            r["validation"]["accuracy"] = 1.0
        return values

    monkeypatch.setattr(evaluation, "members", controlled_members)
    out = tmp / "artifacts/assessment"
    original_load = np.load

    def ordered(path, *a, **kw):
        if Path(path).name == "test_labels.npz":
            assert (out / "lock.json").is_file() and (
                out / "predictions_before_labels.npz"
            ).is_file()
        return original_load(path, *a, **kw)

    monkeypatch.setattr(np, "load", ordered)
    r = evaluation.assess(assessment_plan, out)
    assert r["no_test_selection"] and r["counts"] == {}


def test_current_assessment_never_promotes_legacy_nll_comparison(tmp_path, monkeypatch):
    from minimol import research_cell_vlm_assessment_v2 as current
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    config = tmp_path / "configs/plan.json"
    config.parent.mkdir()
    core.write_json(config, dict(protocol="unit_protocol"))

    def legacy_assess(path, out):
        out.mkdir(parents=True)
        return dict(status="ASSESSED_FROZEN_MODELS", comparison="wrong-old-clipping")

    calls = []

    def corrected(path, protocol, out):
        calls.append(protocol)
        out.mkdir(parents=True)
        return dict(status="ASSESSED_FROZEN_MODELS", comparison="consistent-library-NLL")

    monkeypatch.setattr(current.legacy, "assess", legacy_assess)
    monkeypatch.setattr(current.checks, "correct", corrected)
    r = current.assess(config, tmp_path / "artifacts/passed")
    assert r["comparison"] == "consistent-library-NLL" and r["pipeline"]["correction_is_mandatory"]
    assert calls == ["unit_protocol"]

    def no_go(path, out):
        out.mkdir(parents=True)
        return dict(status="NO_GO_TEST_LABELS_NOT_OPENED")

    monkeypatch.setattr(current.legacy, "assess", no_go)
    r = current.assess(config, tmp_path / "artifacts/no_go")
    assert r["status"] == "NO_GO_TEST_LABELS_NOT_OPENED" and len(calls) == 1
