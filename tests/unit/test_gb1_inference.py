import json
import shutil

import numpy as np
import pytest
import torch

from minimol import gb1_inference as native
from minimol import research_gb1 as gb1
from minimol.hub import core
from minimol.tracking import sha256_file


@pytest.fixture
def bundles(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(native, "WORKSPACE", tmp_path)
    members = []
    for seed in [11, 29, 47]:
        root = tmp_path / "artifacts" / str(seed)
        root.mkdir(parents=True)
        torch.manual_seed(seed)
        model = gb1.network()
        torch.save(model.state_dict(), root / "model.pt")
        (root / "normalization.json").write_text(json.dumps(dict(mean=1., scale=2., fit_split="train")))
        report = dict(schema="minimol_gb1_model_v1", assay_id=gb1.ASSAY, seed=seed, parameters=19073,
                      reference="MVDGVA", sites_zero_based=[1, 2, 3, 4], protocol_sha256="a" * 64,
                      data_report_sha256="b" * 64, code_sha256=sha256_file(gb1.__file__),
                      files={p.name: sha256_file(p) for p in root.iterdir()})
        (root / "report.json").write_text(json.dumps(report))
        members.append(dict(path=str(root), report_sha256=sha256_file(root / "report.json")))
    result = {}
    for mode in ["single", "ensemble"]:
        config = tmp_path / f"{mode}.json"
        config.write_text(json.dumps(dict(schema="minimol_gb1_export_config_v1", mode=mode, members=members)))
        out = tmp_path / "artifacts" / mode
        native.export(config, out)
        result[mode] = out
    return result


def test_relocation_has_no_dependency_on_training_folders(bundles, tmp_path):
    root = tmp_path / "relocated"
    shutil.copytree(bundles["ensemble"], root)
    for seed in [11, 29, 47]:
        shutil.rmtree(tmp_path / "artifacts" / str(seed))
    records = [dict(assay_id=gb1.ASSAY, amino_acids="VDGV"), dict(assay_id=gb1.ASSAY, sequence="MVDGVA")]
    result = native.predict(root, records)
    assert result[0]["prediction"] == pytest.approx(result[1]["prediction"], abs=1e-6)
    assert result[0]["model_count"] == 3
    assert result[0]["seed_disagreement_std"] >= 0
    assert result[0]["wild_type_not_in_training"] is True


def test_fixed_mean_and_input_scope(bundles):
    rows = [dict(assay_id=gb1.ASSAY, amino_acids="AAAA")]
    report, models, state = native.load(bundles["ensemble"])
    x = torch.from_numpy(gb1.features(["AAAA"]).toarray())
    expected = np.mean([gb1.infer(m, x, state)[0] for m in models])
    assert native.predict(bundles["ensemble"], rows)[0]["prediction"] == expected
    assert report["parameters"] == 57219
    assert native.load(bundles["single"])[0]["parameters"] == 19073
    for bad in [dict(amino_acids="AAAA"), dict(assay_id="other", amino_acids="AAAA"),
                dict(assay_id=gb1.ASSAY, amino_acids="AXAA"),
                dict(assay_id=gb1.ASSAY, sequence="AVDGVA"),
                dict(assay_id=gb1.ASSAY, amino_acids="AAAA", sequence="MAAAAA")]:
        with pytest.raises(ValueError):
            native.predict(bundles["single"], [bad])


def test_payload_tamper_detected_before_loading_weights(bundles):
    (bundles["single"] / "seed11.pt").write_bytes(b"not a tensor file")
    with pytest.raises(ValueError, match="payload changed"):
        native.load(bundles["single"])
