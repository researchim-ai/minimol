import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def load(monkeypatch, name):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module(name)


def test_range_file_checks_exact_ranges_caches_and_rejects_unbounded_reads(monkeypatch):
    m = load(monkeypatch, "probe_gene_expansion_v4")
    calls = []

    class Response:
        status = 206
        headers = {"Content-Range": "bytes 2-5/10"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, n):
            assert n == 5
            return b"cdef"

    def request(req, timeout):
        calls.append(req.get_header("Range"))
        assert timeout == 20
        return Response()

    monkeypatch.setattr(m.urllib.request, "urlopen", request)
    file = m.RangeFile("https://example.test/data", 10, budget=4)
    file.seek(2)
    assert file.read(4) == b"cdef"
    file.seek(3)
    assert file.read(2) == b"de"
    assert calls == ["bytes=2-5"] and file.received == 4
    file.seek(0)
    with pytest.raises(ValueError, match="budget"):
        file.read()
    assert len(calls) == 1


def test_range_file_does_not_read_full_response_when_range_is_ignored(monkeypatch):
    m = load(monkeypatch, "probe_gene_expansion_v4")

    class Response:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, n):
            pytest.fail("must reject ignored range before reading body")

    monkeypatch.setattr(m.urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(ValueError, match="exact byte range"):
        m.RangeFile("https://example.test/data", 100).read(4)


def test_rc_predictions_restore_both_strands_and_coordinates(monkeypatch):
    m = load(monkeypatch, "assess_gene_context_v3")
    reverse = np.array([[[0.9, 0.8, 0.7], [0.3, 0.2, 0.1]]])
    expected = np.array([[[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]]])
    np.testing.assert_array_equal(m.restored_rc(reverse), expected)
    np.testing.assert_array_equal(m.restored_rc(m.restored_rc(reverse)), reverse)


def test_reserved_source_rejected_before_target_decoding(monkeypatch, tmp_path):
    m = load(monkeypatch, "prepare_gene_expansion_v4")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m, "sha", lambda path: "unit")
    monkeypatch.setattr(
        m, "select", lambda *a: pytest.fail("must reject before decoding/selection")
    )
    old = tmp_path / "artifacts/gene_multigenus_v2/data"
    old.mkdir(parents=True)
    validation = tmp_path / "validation"
    validation.mkdir()
    (old / "report.json").write_text(
        json.dumps(dict(files={}, validation_data=str(validation), validation_report_sha256="unit"))
    )
    plans = tmp_path / "configs/data"
    plans.mkdir(parents=True)
    (plans / "gene_expansion_v4.json").write_text(
        json.dumps(
            dict(
                results=[dict(url=f"train-{i}", role="train_candidate") for i in range(4)]
                + [dict(url="reserved", role="reserved_assessment_candidate")]
            )
        )
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "download.json").write_text(
        json.dumps([dict(url=x) for x in ["train-0", "train-1", "train-2", "reserved"]])
    )
    with pytest.raises(ValueError, match="preassigned TRAIN"):
        m.build(raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_sparse_metadata_selection_skips_empty_arrow_batches(monkeypatch, tmp_path):
    m = load(monkeypatch, "prepare_gene_expansion_v4")
    path = tmp_path / "sparse.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(identity=i, sequence="ACGT") for i in range(140)]), path
    )
    rows = list(m.selected_rows(path, [0, 139]))
    assert rows == [
        (0, dict(identity=0, sequence="ACGT")),
        (139, dict(identity=139, sequence="ACGT")),
    ]
