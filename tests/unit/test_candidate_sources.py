import json

import pytest

from minimol import research_candidate_sources as sources
from minimol.hub import core


def test_candidate_audit_only_fetches_metadata_not_declared_data_files(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    calls = []

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield json.dumps(self.value).encode()

    def get(url, **kwargs):
        calls.append(url)
        assert '/api/records/' in url
        record = int(url.rsplit('/', 1)[1])
        return Response(dict(id=record, metadata=dict(title="test dataset", publication_date="2025-01-01",
            license=dict(id="cc-by-4.0")), files=[dict(key="large.zip", size=268574239, checksum="md5:test")]))

    monkeypatch.setattr(sources.requests, "get", get)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(schema="minimol_solubility_source_candidates_v1",
                                     records=sources.RECORDS, audit_cutoff_date="2026-12-04")))
    out = tmp_path / "artifacts/audit"
    result = sources.audit(config, out)
    assert len(calls) == 3
    assert not list(out.glob("*.zip"))
    assert all(not x["data_file_checksums_verified"] for x in result["sources"])
    assert all(not x["training_allowed_by_this_audit"] for x in result["sources"])


def test_candidate_list_is_fixed_to_reviewed_record_endpoints(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(schema="minimol_solubility_source_candidates_v1", records=[1])))
    with pytest.raises(ValueError, match="explicit bounded"):
        sources.audit(path, tmp_path / "out")
