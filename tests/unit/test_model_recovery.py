
import pytest
import torch

from minimol import research_model_recovery as recovery
from minimol.hub.core import write_json
from minimol.models.reg_context import ContextRegressor
from minimol.models.reg_edit import EditRegressor
from minimol.tracking import sha256_file


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    import minimol.hub.core as core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(recovery, "WORKSPACE", tmp_path)
    return tmp_path


def config(root, kind, mode="map"):
    source = root / "artifacts/old"
    source.mkdir(parents=True)
    if kind == "edit":
        model = EditRegressor(["assay"], ["activity"], mode)
        meta = dict(
            model_family="edit_reg_v1",
            mode=mode,
            contexts=["assay"],
            activity_contexts=["activity"],
            effect_scales=[0.5],
        )
    else:
        model = ContextRegressor(["assay"])
        meta = dict(model_family="reg_context_v1", contexts=["assay"], means=[1.0], stds=[0.5])
    meta["param_count"] = sum(p.numel() for p in model.parameters())
    torch.save(dict(model_state=model.state_dict(), metadata=meta), source / "checkpoint.pt")
    write_json(
        source / "result.json",
        dict(
            status="completed",
            checkpoint_sha256=sha256_file(source / "checkpoint.pt"),
            param_count=meta["param_count"],
        ),
    )

    def pin(name):
        path = source / name
        return dict(path=str(path), sha256=sha256_file(path))

    path = root / "artifacts/recovery_config.json"
    write_json(
        path,
        dict(
            schema="minimol_own_model_recovery_v1",
            kind=kind,
            result=pin("result.json"),
            checkpoint=pin("checkpoint.pt"),
        ),
    )
    return path


@pytest.mark.parametrize("kind,mode", [("edit", "map"), ("edit", "paired"), ("context", "map")])
def test_own_weights_recover_without_optimizer_and_reload_parity(workspace, kind, mode):
    torch.set_num_threads(2)
    source = config(workspace, kind, mode)
    run = workspace / "artifacts/recovered"
    report = recovery.recover(source, run)
    assert report["training"] is False and report["evaluation_labels_read"] is False
    assert set(p.name for p in run.iterdir()) == {"model.pt", "metadata.json", "report.json"}
    records = (
        [
            dict(
                context="assay",
                reference_id="parent",
                reference_sequence="ACGT" * 10,
                position_zero_based=4,
                alt_index=1,
            )
        ]
        if kind == "edit"
        else [dict(context="assay", sequence="ACGT" * 50)]
    )
    first = recovery.predict(run, records)
    assert first == recovery.predict(run, records)
    assert "prediction" in first[0]
    with pytest.raises(ValueError, match="context"):
        recovery.predict(run, [dict(records[0], context="unknown")])
    (run / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        recovery.runtime(run)


def test_changed_legacy_checkpoint_rejected_before_unpickling(workspace):
    source = config(workspace, "edit")
    (workspace / "artifacts/old/checkpoint.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        recovery.recover(source, workspace / "artifacts/recovered")
    assert not (workspace / "artifacts/recovered").exists()


def test_prediction_replay_requests_no_target_columns(workspace, monkeypatch):
    import numpy as np
    import pandas as pd

    torch.set_num_threads(2)
    source = config(workspace, "edit")
    run = workspace / "artifacts/recovered"
    recovery.recover(source, run)
    frame = pd.DataFrame(
        [
            dict(
                variant_id="v",
                reference_id="r",
                reference_sequence="ACGT" * 10,
                context="assay",
                position_zero_based=3,
                alt_index=0,
                split="test",
            )
        ]
    )
    data = workspace / "data/inputs.parquet"
    data.parent.mkdir()
    frame.to_parquet(data, index=False)
    prediction = recovery.predict(run, frame.to_dict("records"))[0]["prediction"]
    saved = workspace / "artifacts/predictions.npz"
    np.savez(saved, variant_id=np.array(["v"]), mu=np.array([prediction]), y=np.array([999.0]))

    def pin(path):
        return dict(path=str(path), sha256=sha256_file(path))

    cfg = workspace / "artifacts/replay.json"
    write_json(
        cfg,
        dict(
            schema="minimol_historical_prediction_replay_v1",
            inputs=pin(data),
            predictions=pin(saved),
            model_report_sha256=sha256_file(run / "report.json"),
        ),
    )
    original = pd.read_parquet

    def guarded(path, *, columns):
        assert not set(columns) & {"delta", "activity", "pair_activity", "y", "value"}
        return original(path, columns=columns)

    monkeypatch.setattr(recovery.pd, "read_parquet", guarded)
    result = recovery.replay(cfg, run, workspace / "artifacts/replayed.json")
    assert result["status"] == "REPLAYED" and result["max_absolute_error"] == 0
    assert not result["labels_read"] and not result["new_metrics_computed"]
