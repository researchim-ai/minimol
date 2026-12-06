import io
import json

import pandas as pd
import pytest

from minimol import research_b3db_source as source


def fixture(tmp_path, monkeypatch):
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(source, "WORKSPACE", tmp_path)
    payloads = {"LICENSE": b"CC0 1.0 Universal\n",
                "README.md": b"The materials and data under this repo are CC0.\n"}
    columns = "SMILES\tlogBB\tBBB+/BBB-\treference\tgroup\n"
    payloads["B3DB/B3DB_classification.tsv"] = (columns +
        "CCO\thidden\thidden\t1\tA\nCCN\thidden\thidden\t2\tB\nOc1ccccc1\thidden\thidden\t1\tA\n").encode()
    payloads["B3DB/B3DB_regression.tsv"] = (columns + "CCCl\thidden\thidden\t3\tA\n").encode()
    payloads["B3DB/B3DB_classification_external.tsv"] = (columns + "CCN\thidden\thidden\t2\tA\n").encode()
    config = dict(schema="minimol_b3db_source_v1", repository="https://github.com/theochem/B3DB",
                  revision="a" * 40, license="CC0-1.0", raw_directory="data/raw/b3db",
                  files=[dict(path=name, size=len(data), sha=source.blob_sha(data)) for name, data in payloads.items()])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))

    def download(request, **kwargs):
        prefix = "https://raw.githubusercontent.com/theochem/B3DB/" + "a" * 40 + "/"
        assert request.full_url.startswith(prefix)
        return io.BytesIO(payloads[request.full_url.removeprefix(prefix)])

    monkeypatch.setattr(source.urllib.request, "urlopen", download)
    return path, config, payloads


def test_pinned_source_audit_uses_only_structure_and_reference_columns(tmp_path, monkeypatch):
    config, _, _ = fixture(tmp_path, monkeypatch)
    source.fetch(config, tmp_path / "artifacts/receipt.json")
    old = tmp_path / "data/raw/tdc_admet/admet_group/bbb_martins"
    old.mkdir(parents=True)
    (old / "train_val.csv").write_text("Drug,Y\nCCO,hidden\n")
    (old / "test.csv").write_text("Drug,Y\nc1ccccc1,hidden\n")
    original = pd.read_csv

    def guarded(path, **kwargs):
        if kwargs.get("nrows") != 0:
            assert "usecols" in kwargs
            assert not set(kwargs["usecols"]) & {"Y", "logBB", "BBB+/BBB-"}
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    report = source.audit(tmp_path / "data/raw/b3db", tmp_path / "artifacts/audit.json")
    classification = report["datasets"]["B3DB/B3DB_classification.tsv"]
    assert classification["exact_old_bbb_identity_overlap"] == 1
    assert classification["fresh_exact_and_no_nonempty_old_scaffold_overlap"] == 1
    assert not report["labels_decoded"] and not report["split_selected"]


def test_source_checksum_mismatch_never_produces_success_receipt(tmp_path, monkeypatch):
    path, config, _ = fixture(tmp_path, monkeypatch)
    config["files"][0]["sha"] = "0" * 40
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="size/blob hash"):
        source.fetch(path, tmp_path / "artifacts/rejected.json")
    assert not (tmp_path / "artifacts/rejected.json").exists()


def test_source_configuration_cannot_fetch_unreviewed_paths(tmp_path, monkeypatch):
    path, config, _ = fixture(tmp_path, monkeypatch)
    config["files"][0]["path"] = "../../outside.py"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="five reviewed"):
        source.fetch(path, tmp_path / "artifacts/rejected.json")
    assert not (tmp_path / "data/raw/b3db").exists()


def test_tampered_dataset_is_rejected_by_verifier(tmp_path, monkeypatch):
    path, _, _ = fixture(tmp_path, monkeypatch)
    source.fetch(path, tmp_path / "artifacts/receipt.json")
    (tmp_path / "data/raw/b3db/B3DB/B3DB_regression.tsv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        source.verify(tmp_path / "data/raw/b3db")
