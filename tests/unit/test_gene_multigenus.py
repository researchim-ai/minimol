import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def module(monkeypatch, name):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module(name)


def test_progress_can_be_updated_without_overwriting_immutable_reports(monkeypatch, tmp_path):
    m = module(monkeypatch, "train_gene_multigenus_v2")
    path = tmp_path / "progress.json"
    m.progress(path, dict(step=24))
    m.progress(path, dict(step=48))
    assert json.loads(path.read_text()) == dict(step=48)
    assert not path.with_suffix(".tmp").exists()


def test_arrow_selection_keeps_absolute_indices_across_batches(monkeypatch, tmp_path):
    m = module(monkeypatch, "prepare_gene_multigenus_v2")
    path = tmp_path / "rows.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(identity=i, labels=[i, -i]) for i in range(140)]),
        path,
        row_group_size=35,
    )
    rows = list(m.selected_rows(path, [0, 63, 64, 139]))
    assert [i for i, _ in rows] == [0, 63, 64, 139]
    assert [r["labels"] for _, r in rows] == [[0, 0], [63, -63], [64, -64], [139, -139]]


def test_long_crop_coordinates_rc_and_input_immutability(monkeypatch):
    m = module(monkeypatch, "train_gene_multigenus_v2")
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 5, (2, 98304), dtype=np.uint8)
    labels = rng.integers(0, 2, (2, 2, 98304), dtype=np.uint8)
    original = codes.copy(), labels.copy()

    class AlwaysRC:
        def random(self):
            return 0

    x, y = m.crop_arrays(codes, labels, [1], [65536], 32768, AlwaysRC())
    np.testing.assert_array_equal(x[0], np.array([3, 2, 1, 0, 4])[codes[1, 65536:][::-1]])
    np.testing.assert_array_equal(y[0], labels[1, ::-1, 65536:][:, ::-1])
    np.testing.assert_array_equal(codes, original[0])
    np.testing.assert_array_equal(labels, original[1])
    with pytest.raises(ValueError, match="coordinates"):
        m.crop_arrays(codes, labels, [0], [65537], 32768)
