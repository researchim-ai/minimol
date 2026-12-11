import importlib.util
from pathlib import Path

import pyarrow as pa


def load(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "prepare_warmup", scripts / "prepare_gene_warmup_v1.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_subset_selection_never_requests_outcomes_and_is_label_independent(monkeypatch):
    m = load(monkeypatch)
    rows = [
        dict(
            record_id=f"UNIT.{i}", taxaonomy=["Fungi", "unit"], start=i * 4096, end=i * 4096 + 98304
        )
        for i in range(10)
    ]

    class File:
        def __init__(self, path):
            pass

        def iter_batches(self, *, batch_size, columns):
            assert columns == ["record_id", "taxaonomy", "start", "end"]
            yield pa.RecordBatch.from_pylist(rows)

    monkeypatch.setattr(m.pq, "ParquetFile", File)
    metadata, chosen = m.select("unit-train", 4)
    picked = {metadata[i]["record_id"] for i in chosen}
    assert len(picked) == 4
    rows.reverse()
    metadata, chosen = m.select("unit-train", 4)
    assert picked == {metadata[i]["record_id"] for i in chosen}


