"""Study readiness, existing-session composition, metadata binding and native replay."""

import json
from pathlib import Path

import numpy as np
import pytest

from minimol import lab_alpha as alpha
from minimol import lab_study_tasks as tasks
from minimol import research
from minimol.agent_rna import sha


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from minimol import research_sessions as sessions
    from minimol.hub import core

    for module in [alpha, sessions, research, core]:
        monkeypatch.setattr(module, "WORKSPACE", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "src/minimol").mkdir(parents=True)
    (tmp_path / "src/minimol/version.py").write_text("# version1\n")
    plan = dict(
        schema_version="minimol_research_session_v1",
        title="test",
        wall_budget_seconds=30,
        max_attempts_per_job=2,
        jobs=[dict(id="catalog", request=dict(operation="data.list", wall_seconds=10))],
    )
    (tmp_path / "configs/plan.json").write_text(json.dumps(plan))
    asset = tmp_path / "artifacts/input.txt"
    asset.write_text("fixed")
    entry = dict(
        plan="configs/plan.json",
        device="cpu",
        assets=["artifacts/input.txt"],
        file_pins={"artifacts/input.txt": sha(asset)},
        scope="test only",
    )
    catalog = dict(
        schema="minimol_lab_alpha_catalog_v1",
        studies={k: entry for k in ["molecules", "rna", "dna"]},
    )
    path = tmp_path / "configs/catalog.json"
    path.write_text(json.dumps(catalog))
    return tmp_path, path


def test_readiness_missing_changed_and_no_output(workspace):
    root, catalog = workspace
    assert alpha.doctor("molecules", catalog)["status"] == "READY_INPUTS"
    (root / "artifacts/input.txt").write_text("changed")
    assert alpha.doctor("molecules", catalog)["status"] == "INCOMPLETE"
    with pytest.raises(ValueError, match="incomplete"):
        alpha.create("molecules", root / "artifacts/run", catalog)
    assert not (root / "artifacts/run").exists()


def test_create_binds_plan_inputs_and_metadata(workspace):
    root, catalog = workspace
    run = root / "artifacts/run"
    alpha.create("molecules", run, catalog)
    assert alpha.checked(run)[1]["study"] == "molecules"
    with pytest.raises(ValueError):
        alpha.create("molecules", run, catalog)
    (run / "study.json").write_text("{}")
    with pytest.raises(ValueError, match="metadata"):
        alpha.checked(run)


def test_resume_uses_existing_engine_and_verification(workspace, monkeypatch):
    from minimol import research_sessions as sessions
    from minimol.hub.core import write_json

    root, catalog = workspace
    calls = []

    def execute(request, out):
        calls.append(str(out))
        Path(out).mkdir(parents=True)
        report = dict(status="SUCCEEDED", exit_code=0)
        write_json(Path(out) / "report.json", report)
        return report

    monkeypatch.setattr(sessions.research, "execute", execute)
    run = root / "artifacts/run"
    alpha.create("molecules", run, catalog)
    with pytest.raises(ValueError, match="succeed"):
        alpha.verify(run)
    assert alpha.run(run)["status"] == "SUCCEEDED"
    assert alpha.run(run, resume=True)["status"] == "SUCCEEDED"
    assert len(calls) == 1
    assert alpha.verify(run)["independent_agent_evaluated"] is False
    (run / "session/jobs/catalog/attempt_1/report.json").write_text("{}")
    with pytest.raises(ValueError, match="payload"):
        alpha.verify(run)


def test_changed_asset_blocks_run(workspace):
    root, catalog = workspace
    run = root / "artifacts/run"
    alpha.create("molecules", run, catalog)
    (root / "artifacts/input.txt").write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        alpha.run(run)


def test_real_numeric_training_and_exact_portable_reproduction(tmp_path):
    from minimol.lab import reproduce, train

    source = tmp_path / "source.csv"
    source.write_text(
        "x,Y,group,role\n"
        + "".join(f"{i},{i % 2},g{i},{'train' if i < 8 else 'validation'}\n" for i in range(12))
    )
    c = dict(
        task="binary",
        target="Y",
        units="test",
        endpoint="test",
        input=dict(mode="numeric", features=["x"]),
        group_column="group",
        split_column="role",
        primary_metric="auroc",
        direction="maximize",
        split_seed=11,
        model_seed=11,
        validation_fraction=0.2,
    )
    train(source, tmp_path / "a", c)
    reproduce(tmp_path / "a", source, tmp_path / "b")
    assert tasks.molecule_compare(tmp_path / "a", tmp_path / "b")["portable_arrays_exact"]
    (tmp_path / "b/validation_predictions.csv").write_text("changed")
    with pytest.raises(ValueError):
        tasks.molecule_compare(tmp_path / "a", tmp_path / "b")


def test_training_replay_checks_tensors_and_predictions(tmp_path):
    import torch

    for name in ["a", "b"]:
        out = tmp_path / name
        out.mkdir()
        torch.save({"weight": torch.tensor([1.0])}, out / "weights.pt")
        np.savez(out / "validation_predictions.npz", prediction=np.array([0.3]))
        (out / "normalization.json").write_text("{}")
        r = dict(
            seed=11,
            parameters=1,
            protocol_sha256="same",
            best_epoch=1,
            complete_epochs=1,
            optimizer_steps=1,
            files={p.name: sha(p) for p in out.iterdir()},
        )
        (out / "report.json").write_text(json.dumps(r))
    assert tasks.rna_training_replay(tmp_path / "a", tmp_path / "b")["tensors_exact"]
    torch.save({"weight": torch.tensor([2.0])}, tmp_path / "b/weights.pt")
    r = json.loads((tmp_path / "b/report.json").read_text())
    r["files"]["weights.pt"] = sha(tmp_path / "b/weights.pt")
    (tmp_path / "b/report.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="tensors"):
        tasks.rna_training_replay(tmp_path / "a", tmp_path / "b")


def test_dna_crop_fixed_coordinates_no_label_selection(tmp_path):
    fasta = tmp_path / "input.fna"
    fasta.write_text(">ignored\nCCCC\n>chr1\n" + "ACGT" * 20 + "\n>chr2\nAAAA\n")
    gff = tmp_path / "source.gff"
    gff.write_text("##gff-version 3\n")
    c = dict(
        fasta=str(fasta),
        gff=str(gff),
        fasta_sha256=sha(fasta),
        gff_sha256=sha(gff),
        reference_id="chr1",
        start0=12,
        length=24,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c))
    tasks.dna_input(path, tmp_path / "out.json")
    record = json.loads((tmp_path / "out.json").read_text())["records"][0]
    assert record["sequence"] == "ACGT" * 6 and record["reference_start0"] == 12
    assert record["split"] == "development"
    gff.write_text("changed")
    with pytest.raises(ValueError, match="bytes changed"):
        tasks.dna_input(path, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_carbon_typed_request_requires_explicit_device_and_bound_paths(workspace):
    root, _ = workspace
    (root / "configs/snapshot.json").write_text("{}")
    request = dict(
        operation="lab.carbon.run",
        parameters=dict(
            config="configs/snapshot.json",
            input="artifacts/input.txt",
            scenario="cds_tracks",
            device="cuda:0",
        ),
    )
    _, _, argv = research.prepare(request, root / "artifacts/job")
    assert argv[2:4] == ["minimol.lab_study_tasks", "carbon-run"]
    assert "--device" in argv and argv[argv.index("--device") + 1] == "cuda:0"
    request["parameters"].pop("device")
    with pytest.raises(ValueError, match="unknown"):
        research.prepare(request, root / "artifacts/job")
