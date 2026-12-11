import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from minimol.parquet_sealed import float32_bits, select_float


@pytest.mark.parametrize("dictionary", [True, False])
@pytest.mark.parametrize("compression", ["snappy", "NONE"])
def test_integer_only_reader_matches_float_bits_across_rowgroups(tmp_path, dictionary, compression):
    p = tmp_path / "targets.parquet"
    values = [np.float32(0.0), np.float32(-0.0), np.float32(1.25), None, np.float32(-3.2)] * 33
    pq.write_table(
        pa.table({"target": pa.array(values, type=pa.float32())}),
        p,
        use_dictionary=dictionary,
        compression=compression,
        row_group_size=39,
    )
    bits, valid = float32_bits(p, "target")
    assert bits.dtype == np.uint32
    expected = np.array([v if v is not None else 0 for v in values], np.float32)
    assert np.array_equal(bits, expected.view(np.uint32))
    assert np.array_equal(valid, np.array([v is not None for v in values]))
    rows = np.flatnonzero(valid)[::3]
    assert np.array_equal(select_float(bits, valid, rows), expected[rows].astype(float))
    with pytest.raises(ValueError, match="null"):
        select_float(bits, valid, [3])


def test_unselected_nonfinite_targets_are_not_materialized(tmp_path):
    p = tmp_path / "targets.parquet"
    pq.write_table(pa.table({"target": pa.array([1.0, 2.0, np.inf, np.nan], type=pa.float32())}), p)
    bits, valid = float32_bits(p, "target")
    assert select_float(bits, valid, [0, 1]).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="finite"):
        select_float(bits, valid, [2])
