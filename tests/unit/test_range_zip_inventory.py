import importlib.util
import io
import zipfile

import pytest

from minimol.data.range_zip import RangeZipReader


def test_zip_inventory_and_readmes_do_not_fetch_measurement_payload():
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("MPRA_Datasets/Training/data.tsv", b"x" * 2_000_000)
        archive.writestr("MPRA_Datasets/Training/Readme", "Training protocol, not labels")
        archive.writestr("MPRA_Datasets/Validation/Readme", "Validation protocol, not labels")
    payload = target.getvalue()
    reader = RangeZipReader("fixture", len(payload), fetch=lambda a, b: payload[a : b + 1])
    spec = importlib.util.spec_from_file_location(
        "inventory", "scripts/audit_gosai_archive_inventory.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    members, readmes = module.inspect(reader)
    assert len(members) == 3 and len(readmes) == 2
    assert reader.transferred < 10000
    assert all(len(chunk) < 10000 for _, chunk in reader._chunks)


def test_budget_prevents_full_archive_read_and_short_range_is_rejected():
    reader = RangeZipReader(
        "fixture", 1_000_000, max_transfer=1000, fetch=lambda a, b: b"x" * (b - a + 1)
    )
    with pytest.raises(ValueError, match="budget"):
        reader.read()
    assert reader.transferred == 0
    short = RangeZipReader("fixture", 1000, fetch=lambda a, b: b"x")
    with pytest.raises(ValueError, match="length"):
        short.read(10)


def test_range_cache_reuses_bytes_without_second_transfer():
    data = b"a" * 1000
    reader = RangeZipReader("fixture", 1000, fetch=lambda a, b: data[a : b + 1])
    assert len(reader.read(100)) == 100
    reader.seek(10)
    assert len(reader.read(20)) == 20 and reader.transferred == 100 and len(reader.requests) == 1


def test_server_ignoring_range_never_has_its_full_body_consumed(monkeypatch):
    import requests

    class Response:
        status_code = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        @property
        def raw(self):
            raise AssertionError("must not read a bulk response")

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    reader = RangeZipReader("fixture", 1000)
    with pytest.raises(ValueError, match="bulk download refused"):
        reader.read(100)
