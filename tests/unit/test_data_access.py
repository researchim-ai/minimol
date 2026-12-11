import hashlib
import io
import json
from pathlib import Path

import pytest

from minimol import data_access as d


def fixture(root):
    body = b"molecule,value\nCCO,1\n"
    asset = dict(
        key="file1",
        path="data/raw/example.csv",
        role="raw",
        download_url="https://example.org/data.csv",
        sha256=hashlib.sha256(body).hexdigest(),
        bytes=len(body),
    )
    source = dict(
        id="example",
        source_url="https://example.org",
        terms=dict(license="CC-BY-4.0"),
        assets=[asset],
    )
    m = root / d.MANIFEST
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps(dict(schema="minimol_data_access_v1", sources=[source])))
    return source, body


class Response(io.BytesIO):
    def geturl(self):
        return "https://example.org/data.csv"


def test_fetch_then_verify_and_cached_fetch_never_contacts_network(tmp_path, monkeypatch):
    source, body = fixture(tmp_path)
    assert d.describe(tmp_path, source)["local_data_available"] is False
    monkeypatch.setattr(d.urllib.request, "urlopen", lambda *a, **k: Response(body))
    assert d.fetch(tmp_path, source, "file1")["status"] == "DOWNLOADED"
    monkeypatch.setattr(
        d.urllib.request, "urlopen", lambda *a, **k: pytest.fail("cached fetch used network")
    )
    assert d.fetch(tmp_path, source, "file1")["status"] == "CACHED"
    assert d.describe(tmp_path, source, True)["assets"][0]["state"] == "MATCH"
    (tmp_path / source["assets"][0]["path"]).write_text("existing different data")
    with pytest.raises(ValueError, match="preserve"):
        d.fetch(tmp_path, source, "file1")


def test_corrupt_download_is_removed_without_destination(tmp_path, monkeypatch):
    source, body = fixture(tmp_path)
    monkeypatch.setattr(d.urllib.request, "urlopen", lambda *a, **k: Response(b"wrong"))
    with pytest.raises(ValueError, match="checksum"):
        d.fetch(tmp_path, source, "file1")
    assert not (tmp_path / source["assets"][0]["path"]).exists()
    assert not list(tmp_path.rglob(".minimol-download-*"))


def test_escape_and_symlink_paths_are_rejected(tmp_path):
    for path in ["../escape", "/tmp/outside.csv", "README.md"]:
        with pytest.raises(ValueError, match="cache"):
            d.location(tmp_path, path)
    (tmp_path / "data").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="cache"):
        d.location(tmp_path, "data/escape.csv")


def test_metadata_receipt_is_not_available_data(tmp_path):
    source, _ = fixture(tmp_path)
    source["assets"][0].update(role="metadata")
    p = tmp_path / source["assets"][0]["path"]
    p.parent.mkdir(parents=True)
    p.write_text("receipt only")
    r = d.describe(tmp_path, source)
    assert r["metadata_only"] and not r["local_data_available"]


def test_index_contract_and_missing_files_are_explicit(tmp_path, capsys):
    source, _ = fixture(tmp_path)
    assert d.load(tmp_path)["example"] == source
    assert d.main(["--root", str(tmp_path), "verify", "example"]) == 1
    assert json.loads(capsys.readouterr().out)["assets"][0]["state"] == "MISSING"
    assert d.main(["--root", str(tmp_path), "list", "--available"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_actual_index_covers_all_catalog_sources_and_pins_direct_downloads():
    root = Path(__file__).resolve().parents[2]
    actual = d.load(root)
    index = json.loads((root / d.MANIFEST).read_text())
    catalog = json.loads((root / index["source_catalog"]).read_text())
    assert set(actual) == {s["id"] for s in catalog["sources"]}
    for s in actual.values():
        for a in s["assets"]:
            if "download_url" in a:
                assert a["sha256"] and a["download_url"].startswith("https://")
