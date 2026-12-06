import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from minimol import research_gb1 as gb1
from minimol.hub.core import write_json
from minimol.tracking import sha256_file


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    import minimol.hub.core as core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    source = tmp_path / "data/raw/source"
    source.mkdir(parents=True)
    rows = []
    for i, letters in enumerate(itertools.product("AC", gb1.AA, gb1.AA, "AC")):
        sequence = "".join(letters)
        mutant = ":".join(
            f"{a}{j + 1}{b}" for j, (a, b) in enumerate(zip("VDGV", sequence, strict=True))
        )
        rows.append(
            dict(
                DMS_id=gb1.ASSAY,
                target_seq="VDGV",
                mutated_sequence=sequence,
                mutant=mutant,
                DMS_score=float(i % 17) + float(letters[0] == letters[3]),
            )
        )
    pd.DataFrame(rows).to_parquet(source / "assay.parquet", index=False)
    write_json(
        source / "report.json",
        dict(
            schema="minimol_gb1_source_v1",
            assay_id=gb1.ASSAY,
            rights="LOCAL_USE",
            retained_sha256=sha256_file(source / "assay.parquet"),
        ),
    )
    root = tmp_path / "artifacts/data"
    report = gb1.prepare(source, root)
    protocol = tmp_path / "artifacts/protocol.json"
    write_json(
        protocol,
        dict(
            schema="minimol_gb1_protocol_v1",
            assay_id=gb1.ASSAY,
            seeds=gb1.SEEDS,
            epochs=60,
            batch=8192,
            lr=0.001,
            weight_decay=0.001,
            patience=12,
            min_epochs=15,
            selection="validation_spearman_then_mae",
            loss="MSE_train_standardized",
            additive_alpha=1.0,
            pairwise_alpha=10.0,
            ensemble_weights=[1 / 3] * 3,
            data=str(root),
            data_report_sha256=sha256_file(root / "report.json"),
        ),
    )
    return tmp_path, source, root, protocol, report


def test_data_reconstructs_mutations_and_blocks_context_pairs(dataset):
    _, _, root, _, report = dataset
    groups = []
    for name in ["train", "validation", "test_inputs"]:
        frame = pd.read_parquet(root / f"{name}.parquet")
        assert frame.amino_acids.str.slice(1, 3).equals(frame.group_id)
        groups.append(set(frame.group_id))
    assert all(not a & b for a, b in itertools.combinations(groups, 2))
    assert sum(v["rows"] for v in report["counts"].values()) == 1600
    assert "value" not in pd.read_parquet(root / "test_inputs.parquet")


def test_features_and_parameter_count():
    x = gb1.features(["VDGV", "AAAA"])
    pair = gb1.features(["VDGV", "AAAA"], pairs=True)
    assert x.shape == (2, 80) and pair.shape == (2, 2480)
    assert (x.sum(1) == 4).all() and (pair.sum(1) == 10).all()
    assert sum(p.numel() for p in gb1.network().parameters()) == 19073
    with pytest.raises(ValueError):
        gb1.features(["AAAAA"])
    with pytest.raises(ValueError):
        gb1.features(["AXAA"])


def test_controls_and_training_never_decode_test_and_native_parity(dataset, monkeypatch):
    tmp, _, root, protocol, _ = dataset
    original = gb1.pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not Path(path).name.startswith("test_")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(gb1.pd, "read_parquet", guarded)
    gb1.controls(protocol, tmp / "artifacts/control")
    run = tmp / "artifacts/model"
    report = gb1.train(protocol, run, seed=11, seconds=10)
    assert report["completed_epochs"] >= 1 and not report["test_labels_read"]
    records = [dict(amino_acids="VDGV", assay_id=gb1.ASSAY)]
    first = gb1.predict(run, records)
    assert first == gb1.predict(run, records)
    with pytest.raises(ValueError, match="assay"):
        gb1.predict(run, [dict(amino_acids="VDGV")])
    with pytest.raises(ValueError, match="exactly one"):
        gb1.predict(run, [dict(amino_acids="VDGV", sequence="VDGV", assay_id=gb1.ASSAY)])
    (run / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="payload changed"):
        gb1.runtime(run)


def test_bad_reconstruction_and_duplicate_variants_rejected(dataset):
    tmp, source, _, _, _ = dataset
    frame = pd.read_parquet(source / "assay.parquet")
    frame.loc[0, "mutated_sequence"] = "AAAA"
    frame.loc[0, "mutant"] = "D1A"
    frame.to_parquet(source / "assay.parquet", index=False)
    r = gb1.read_json(source / "report.json")
    r["retained_sha256"] = sha256_file(source / "assay.parquet")
    write_json(source / "report.json", r)
    with pytest.raises(ValueError, match="reference mismatch"):
        gb1.prepare(source, tmp / "artifacts/bad")


def test_assessment_is_locked_and_predictions_saved_before_labels(dataset, monkeypatch):
    tmp, _, root, protocol, _ = dataset
    control = tmp / "artifacts/control"
    gb1.controls(protocol, control)
    runs = []
    for seed in gb1.SEEDS:
        run = tmp / f"artifacts/seed{seed}"
        gb1.train(protocol, run, seed=seed, seconds=10)
        runs.append(run)
    out = tmp / "artifacts/evaluation"
    original = gb1.pd.read_parquet

    def guarded(path, *args, **kwargs):
        if Path(path).name == "test_labels.parquet":
            assert (out / "lock.json").is_file()
            assert (out / "predictions_before_labels.parquet").is_file()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(gb1.pd, "read_parquet", guarded)
    result = gb1.evaluate(protocol, runs, control, out)
    assert result["no_test_selection"] and result["single_parameters"] == 19073
    assert result["ensemble_parameters"] == 57219
    with pytest.raises(ValueError, match="three seeds"):
        gb1.evaluate(protocol, runs[:1], control, tmp / "artifacts/invalid")


def test_changed_data_pin_and_gpu1_are_rejected(dataset):
    _, _, root, protocol, _ = dataset
    with pytest.raises(ValueError, match="GPU0"):
        gb1.setup("cuda:1")
    (root / "test_labels.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned data"):
        gb1.config(protocol)


def test_constant_metrics_remain_explicitly_undefined():
    result = gb1.metrics(np.arange(4), np.zeros(4))
    assert result["spearman"] is None


def test_fixed_ensemble_matches_all_three_seeds_and_pins(dataset):
    import shutil

    from minimol import research_gb1_ensemble as ensemble

    tmp, _, _, protocol, _ = dataset
    members = []
    for seed in gb1.SEEDS:
        run = tmp / f"artifacts/seed{seed}"
        gb1.train(protocol, run, seed=seed, seconds=10)
        members.append(dict(path=str(run), report_sha256=sha256_file(run / "report.json")))
    config_dir = tmp / "configs"
    config_dir.mkdir()
    copied_protocol = config_dir / "protocol.json"
    shutil.copyfile(protocol, copied_protocol)
    config = tmp / "artifacts/ensemble_config.json"
    write_json(
        config,
        dict(
            schema="minimol_gb1_ensemble_plan_v1",
            protocol=str(copied_protocol),
            weights=[1 / 3] * 3,
            members=members,
        ),
    )
    out = tmp / "artifacts/ensemble"
    report = ensemble.build(config, out)
    assert report["parameters"] == 57219
    rows = [dict(amino_acids="VDGV", assay_id=gb1.ASSAY)]
    expected = np.mean([gb1.predict(m["path"], rows)[0]["prediction"] for m in members])
    actual = ensemble.predict(out, rows)[0]
    assert actual["prediction"] == pytest.approx(expected, abs=1e-12)
    assert actual["seed_disagreement_std"] >= 0
    (Path(members[1]["path"]) / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="payload changed"):
        ensemble.predict(out, rows)
