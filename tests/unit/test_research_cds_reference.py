from pathlib import Path

import numpy as np
import pytest

from minimol import research_cds_data as data
from minimol import research_cds_reference as cds
from minimol.hub.core import write_json
from minimol.tracking import sha256_file


def test_coordinates_strand_overlap_and_boundary_parent_identity():
    sequence = "ACGT" * 10
    gff = "chr\tx\tCDS\t2\t8\t.\t+\t0\tID=a;Parent=geneA\nchr\tx\tCDS\t5\t12\t.\t-\t1\tID=b;Parent=geneB\n"
    y, genes, n = data.annotate(sequence, "chr", gff)
    assert n == 2 and genes == {"geneA": (1, 8), "geneB": (4, 12)}
    assert y[0, 1] == 1 and y[0, 0] == 0 and y[0, 8] == 0
    assert y[:, 4:8].all()
    with pytest.raises(ValueError, match="circular interval"):
        data.annotate(sequence, "chr", gff.replace("\t12\t", "\t42\t"))


def test_unknown_and_edge_masks_cover_the_cnn_receptive_field():
    sequence = "A" * 512 + "N" + "C" * 511
    w = data.windows(sequence, np.zeros((2, 1024), np.uint8), [0])
    assert not w["mask"][0, : data.EDGE].any() and not w["mask"][0, -data.EDGE :].any()
    assert not w["mask"][0, 512]
    assert data.EDGE >= cds.network().receptive_field_bp // 2
    assert sum(p.numel() for p in cds.network().parameters()) == 39298


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    import minimol.hub.core as core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    root = tmp_path / "artifacts/data"
    root.mkdir(parents=True)
    rng = np.random.default_rng(11)
    for role, n in [("train", 4), ("validation", 2), ("test", 2)]:
        c = rng.integers(0, 4, (n, 1024), dtype=np.uint8)
        y = np.stack([c == 0, c == 3], axis=1).astype(np.uint8)
        mask = np.ones((n, 1024), bool)
        mask[:, : data.EDGE] = False
        mask[:, -data.EDGE :] = False
        if role == "test":
            np.savez_compressed(
                root / "test_inputs.npz", codes=c, mask=mask, starts=np.arange(n) * 1024
            )
            np.savez_compressed(root / "test_labels.npz", labels=y)
        else:
            np.savez_compressed(
                root / f"{role}.npz", codes=c, labels=y, mask=mask, starts=np.arange(n) * 1024
            )
    write_json(
        root / "report.json",
        dict(
            schema="minimol_cds_reference_data_v1",
            edge=data.EDGE,
            width=1024,
            scope="synthetic unit fixture only",
            counts={},
            sources=[],
            files={p.name: sha256_file(p) for p in root.iterdir()},
        ),
    )
    protocol = tmp_path / "artifacts/protocol.json"
    write_json(
        protocol,
        dict(
            schema="minimol_cds_reference_protocol_v1",
            seeds=cds.SEEDS,
            epochs=30,
            batch=64,
            lr=0.001,
            weight_decay=0.001,
            patience=7,
            min_epochs=8,
            selection="validation_macro_MCC",
            threshold=0.5,
            kmer_k=7,
            prior_strength=20.0,
            data=str(root),
            data_report_sha256=sha256_file(root / "report.json"),
        ),
    )
    return tmp_path, root, protocol


def test_training_baseline_and_native_predict_do_not_decode_test(dataset, monkeypatch):
    tmp, _, protocol = dataset
    original = cds.np.load

    def guarded(path, *args, **kwargs):
        assert not Path(path).name.startswith("test_")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(cds.np, "load", guarded)
    cds.baseline(protocol, tmp / "artifacts/control")
    run = tmp / "artifacts/model"
    report = cds.train(protocol, run, seed=11, seconds=2)
    assert not report["teacher_used"] and report["parameters"] == 39298
    seq = "ACGT" * 128 + "N" + "ACGT" * 127 + "AAA"
    result = cds.predict(run, [dict(sequence=seq)])[0]
    assert len(result["p_cds_plus"]) == 1024 and len(result["p_cds_minus"]) == 1024
    assert not result["valid_mask"][512] and not result["valid_mask"][0]
    (run / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        cds.runtime(run)


def test_all_test_predictions_are_saved_before_target_decode(dataset, monkeypatch):
    tmp, _, protocol = dataset
    control = tmp / "artifacts/control"
    cds.baseline(protocol, control)
    runs = []
    for seed in cds.SEEDS:
        run = tmp / f"artifacts/seed{seed}"
        cds.train(protocol, run, seed=seed, seconds=2)
        runs.append(run)
    out = tmp / "artifacts/evaluation"
    original = cds.np.load

    def guarded(path, *args, **kwargs):
        if Path(path).name == "test_labels.npz":
            assert (out / "lock.json").is_file() and (
                out / "predictions_before_labels.npz"
            ).is_file()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(cds.np, "load", guarded)
    r = cds.evaluate(protocol, runs, control, out)
    assert r["single_parameters"] == 39298 and r["ensemble_parameters"] == 117894
    assert r["no_test_selection"]


def test_kmer_unknowns_and_constant_prediction_diagnostic():
    c = np.array([[0, 1, 2, 3, 0, 1, 2, 3, 4, 0]], np.uint8)
    ids, valid = cds.kmer(c)
    assert ids.shape == (1, 4) and valid[0, 0] and not valid[0, -1]
    y = np.array([[[0, 1, 0, 1], [1, 0, 1, 0]]], np.uint8)
    r = cds.metrics(y, np.zeros_like(y), np.ones((1, 4), bool), ap=True)
    assert r["macro_mcc"] == 0 and r["macro_f1"] == 0


def test_fixed_cds_ensemble_and_member_corruption(dataset):
    from minimol import research_cds_ensemble as ensemble

    tmp, _, protocol = dataset
    members = []
    for seed in cds.SEEDS:
        run = tmp / f"artifacts/seed{seed}"
        cds.train(protocol, run, seed=seed, seconds=2)
        members.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
    config = tmp / "artifacts/ensemble_config.json"
    write_json(
        config,
        dict(schema="minimol_cds_reference_ensemble_plan_v1", weights=[1 / 3] * 3, members=members),
    )
    out = tmp / "artifacts/ensemble"
    report = ensemble.build(config, out)
    assert report["parameters"] == 117894
    records = [dict(sequence="ACGT" * 256)]
    expected = np.mean([cds.predict(m["path"], records)[0]["p_cds_plus"] for m in members], axis=0)
    actual = ensemble.predict(out, records)[0]
    np.testing.assert_allclose(actual["p_cds_plus"], expected, rtol=0, atol=1e-12)
    assert actual["model_count"] == 3
    (Path(members[0]["path"]) / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        ensemble.predict(out, records)
