import importlib.util
import json
from pathlib import Path

import pytest

from minimol import cyp_inference as native
from minimol import cyp_runtime as runtime


def test_invalid_payloads_rejected_before_weights(tmp_path):
    for payload in [
        {},
        {"endpoint": "unknown", "smiles": ["CCO"]},
        {"endpoint": native.ENDPOINTS[0], "smiles": [123]},
        {"endpoint": native.ENDPOINTS[0], "smiles": []},
        {"endpoint": native.ENDPOINTS[0], "smiles": ["C" * 8193]},
    ]:
        with pytest.raises(ValueError):
            runtime.predict(tmp_path / "absent", payload)
    with pytest.raises(ValueError):
        runtime.predict(tmp_path, {"endpoint": native.ENDPOINTS[0], "smiles": ["C"]}, single=1)


def test_bundle_tampering_rejected_before_tensor_loading(tmp_path):
    names = {"LICENSE-WEIGHTS", "SOURCE_NOTICE.md", "MODEL_CARD.md"}
    for endpoint in native.ENDPOINTS:
        names.add(endpoint + "/normalization.json")
        names.update(endpoint + f"/seed{seed}.pt" for seed in native.SEEDS)
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"not a tensor; integrity check precedes deserialization")
    m = dict(
        schema="minimol_cyp_binary_bundle_v1",
        endpoints=native.ENDPOINTS,
        seeds=native.SEEDS,
        code_pins=dict(native=runtime.sha(native.__file__), runtime=runtime.sha(runtime.__file__)),
        files={name: runtime.sha(tmp_path / name) for name in names},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    runtime.manifest(tmp_path)
    (tmp_path / native.ENDPOINTS[0] / "seed11.pt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="integrity"):
        runtime.manifest(tmp_path)


def restorer():
    path = Path(__file__).resolve().parents[2] / "scripts/restore_cyp_data_v1.py"
    spec = importlib.util.spec_from_file_location("restore_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_restore_validates_all_files_before_writing_and_preserves_destinations(tmp_path):
    mod = restorer()
    asset = tmp_path / "asset"
    workspace = tmp_path / "checkout"
    asset.mkdir()
    rel = (
        "artifacts/admet_canonical_v1/prepare_agent_run/data/" + native.ENDPOINTS[0] + "/train.csv"
    )
    p = asset / rel
    p.parent.mkdir(parents=True)
    p.write_text("Drug,Y\nCCO,1\n")
    m = dict(
        schema="minimol_cyp_reproduction_data_v1",
        endpoints=native.ENDPOINTS,
        files={rel: mod.sha(p)},
    )
    (asset / "manifest.json").write_text(json.dumps(m))
    p.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        mod.restore(asset, workspace)
    assert not workspace.exists()
    p.write_text("Drug,Y\nCCO,1\n")
    assert mod.restore(asset, workspace)["files"] == 1
    target = workspace / rel
    target.write_text("existing research")
    with pytest.raises(ValueError, match="preserve"):
        mod.restore(asset, workspace)
    assert target.read_text() == "existing research"


def test_restore_refuses_unreviewed_destination(tmp_path):
    mod = restorer()
    asset = tmp_path / "asset"
    p = asset / "artifacts/unreviewed.txt"
    p.parent.mkdir(parents=True)
    p.write_text("unreviewed")
    (asset / "manifest.json").write_text(
        json.dumps(
            dict(
                schema="minimol_cyp_reproduction_data_v1",
                endpoints=native.ENDPOINTS,
                files={"artifacts/unreviewed.txt": mod.sha(p)},
            )
        )
    )
    with pytest.raises(ValueError, match="allowlist"):
        mod.restore(asset, tmp_path / "workspace")
