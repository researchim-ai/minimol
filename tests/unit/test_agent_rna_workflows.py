import json
import subprocess
import sys
from pathlib import Path

import pytest

from minimol import agent_data, agent_rna, data_access, research


def index_fixture(root):
    raw = root / "data/raw/fixture.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("source payload; not measured biological data")
    source = dict(
        id="rna.fixture",
        title="Unit source",
        domain="sequence",
        version="v1",
        source_url="https://example.org/source",
        citation="unit fixture",
        terms=dict(license="unit fixture", recorded_status="LOCAL_USE", evidence="fixture"),
        assets=[
            dict(
                key="file1",
                path="data/raw/fixture.txt",
                role="raw",
                sha256=data_access.sha(raw),
                bytes=raw.stat().st_size,
                download_url="https://example.org/file",
            )
        ],
    )
    p = root / data_access.MANIFEST
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(dict(schema="minimol_data_access_v1", sources=[source])))
    return p, raw


def bundle_fixture(root):
    root.mkdir()
    for name in [
        "normalization.json",
        "MODEL_CARD.md",
        "SOURCE_NOTICE.md",
        "LICENSE-WEIGHTS",
        "seed11.pt",
        "seed29.pt",
        "seed47.pt",
    ]:
        (root / name).write_text("unit-only bytes; not deserializable tensors")
    here = Path(agent_rna.__file__).parent
    m = dict(
        schema="minimol_rna_stability_bundle_v1",
        seeds=[11, 29, 47],
        contexts=["saluki_human_pc1", "saluki_mouse_pc1"],
        parameters_per_single=24762,
        parameters_per_ensemble=74286,
        runtime_sha256={
            k: agent_rna.sha(here / v)
            for k, v in dict(
                inference="rna_stability_inference.py",
                network="rna_stability_runtime.py",
                regions="mrna_runtime.py",
                numeric="lab_runtime.py",
            ).items()
        },
        files={p.name: agent_rna.sha(p) for p in root.iterdir()},
    )
    (root / "manifest.json").write_text(json.dumps(m))
    return root


def test_dataset_artifacts_verify_bytes_and_cache_without_network(tmp_path, monkeypatch):
    _, raw = index_fixture(tmp_path)
    assert agent_data.perform("available", root=tmp_path)["count"] == 1
    assert agent_data.perform("verify", root=tmp_path, source="rna.fixture")["status"] == "PASS"

    def forbidden(*args, **kwargs):
        pytest.fail("cached fetch must not request the network")

    monkeypatch.setattr(data_access.urllib.request, "urlopen", forbidden)
    result = agent_data.perform("fetch", root=tmp_path, source="rna.fixture", asset="file1")
    assert result["result"]["status"] == "CACHED"
    raw.write_text("changed")
    assert (
        agent_data.perform("verify", root=tmp_path, source="rna.fixture")["status"] == "INCOMPLETE"
    )


def test_metadata_only_is_not_verified_data_and_cli_preserves_outputs(tmp_path, monkeypatch):
    p, raw = index_fixture(tmp_path)
    m = json.loads(p.read_text())
    m["sources"][0]["assets"][0]["role"] = "metadata"
    p.write_text(json.dumps(m))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "artifacts/result.json"
    assert agent_data.main(["verify", "--source", "rna.fixture", "--out", str(out)]) == 1
    assert json.loads(out.read_text())["status"] == "INCOMPLETE"
    assert agent_data.perform("available", root=tmp_path)["count"] == 0
    with pytest.raises(SystemExit):
        agent_data.main(["index", "--out", str(out)])
    assert raw.exists()


def test_inspection_is_stdlib_only_and_never_deserializes_weights(tmp_path):
    root = bundle_fixture(tmp_path / "bundle")
    result = agent_rna.inspect(root)
    assert not result["tensor_deserialization"]
    record = result["input_json_schema"]["properties"]["records"]["items"]
    assert "splice" in record["required"] and record["additionalProperties"] is False
    script = """import sys
class Guard:
 def find_spec(self,fullname,*args):
  if fullname.split('.')[0] in {'torch','numpy','pandas','pyarrow'}:raise RuntimeError('heavy imports forbidden')
sys.meta_path.insert(0,Guard())
from minimol.agent_rna import inspect
assert inspect(sys.argv[1])['status']=='PASS'
"""
    subprocess.run(
        [sys.executable, "-c", script, str(root)], check=True, capture_output=True, text=True
    )
    (root / "seed11.pt").write_text("tampered")
    with pytest.raises(ValueError, match="integrity"):
        agent_rna.inspect(root)


def test_inspection_refuses_extra_files_or_context_override(tmp_path):
    root = bundle_fixture(tmp_path / "bundle")
    (root / "unlisted.pt").write_text("extra")
    with pytest.raises(ValueError, match="exact inference"):
        agent_rna.inspect(root)
    (root / "unlisted.pt").unlink()
    m = json.loads((root / "manifest.json").read_text())
    m["contexts"] = ["other_cell"]
    (root / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="contexts/runtime"):
        agent_rna.inspect(root)


def test_replay_compares_prediction_values_and_units_not_biological_targets(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    row = dict(prediction=1.0, units="saluki_human_pc1", model_count=3, research_only=True)
    a.write_text(json.dumps([row]))
    b.write_text(json.dumps([row]))
    assert agent_rna.replay(a, b)["exact_match"]
    a.write_text(json.dumps([{**row, "prediction": 2.0}]))
    out = tmp_path / "result.json"
    assert (
        agent_rna.main(
            ["replay", "--predictions", str(a), "--reference", str(b), "--out", str(out)]
        )
        == 1
    )
    assert json.loads(out.read_text())["status"] == "FAIL"
    a.write_text(json.dumps([{**row, "units": "hours"}]))
    with pytest.raises(ValueError, match="units/model"):
        agent_rna.replay(a, b)
    a.write_text(json.dumps([{**row, "prediction": True}]))
    with pytest.raises(ValueError, match="finite numeric"):
        agent_rna.replay(a, b)


def test_new_typed_routes_validate_paths_and_keep_boolean_flags_static(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(research, "WORKSPACE", tmp_path)
    bundle = tmp_path / "artifacts/bundle"
    bundle.mkdir(parents=True)
    input = tmp_path / "artifacts/input.json"
    input.write_text("{}")
    _, _, argv = research.prepare(
        dict(
            operation="rna.stability.single.predict",
            parameters=dict(bundle=str(bundle), input=str(input)),
        ),
        tmp_path / "artifacts/out",
    )
    assert argv.count("--single") == 1 and argv[2] == "minimol.rna_stability_inference"
    with pytest.raises(ValueError, match="appropriate local"):
        research.prepare(
            dict(operation="rna.native.inspect", parameters=dict(bundle="/etc")),
            tmp_path / "artifacts/escape",
        )
    with pytest.raises(ValueError, match="unknown"):
        research.prepare(
            dict(
                operation="dataset.fetch",
                parameters=dict(source="rna.fixture", asset="file1", shell="sh"),
            ),
            tmp_path / "artifacts/bad",
        )
    assert "rna.stability.train" in research.capabilities()["tools"]


def test_sessions_pin_dataset_index_even_when_request_only_names_source(tmp_path, monkeypatch):
    from minimol import research_sessions as sessions
    from minimol.hub import core

    path, _ = index_fixture(tmp_path)
    for module in [research, sessions, core]:
        monkeypatch.setattr(module, "WORKSPACE", tmp_path)
    plan = dict(
        schema_version="minimol_research_session_v1",
        title="Dataset manifest identity",
        wall_budget_seconds=30,
        jobs=[
            dict(
                id="source",
                request=dict(
                    operation="dataset.show", parameters=dict(source="rna.fixture"), wall_seconds=10
                ),
            )
        ],
    )
    root = tmp_path / "artifacts/session"
    sessions.create(plan, root)
    state = json.loads((root / "state.json").read_text())
    assert str(path.resolve()) in state["literal_inputs"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="input identity changed"):
        sessions.run(root)
