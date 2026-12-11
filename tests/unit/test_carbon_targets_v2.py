import numpy as np
import pytest

from minimol.carbon_targets_v2 import signed_occupancy_row
from minimol.carbon_training_data import carbon_row


def fixture():
    raw = np.zeros((2, 98304), np.int8)
    raw[0, 5], raw[1, 11] = -2, 2
    return dict(
        sequence="A" * 98304,
        **{"label+": raw[0], "label-": raw[1]},
        record_id="UNIT",
        taxaonomy=["unit"],
        topology="linear",
        mol_type="DNA",
        start=123,
        end=123 + 98304,
        gene_ratio=2 / 98304,
    )


def test_signed_two_is_cds_occupancy_not_phase_or_multiple_targets():
    row = fixture()
    _, raw, binary, _ = signed_occupancy_row(row)
    assert raw.dtype == np.int8 and raw[0, 5] == -2 and raw[1, 11] == 2
    assert binary[0, 5] == binary[1, 11] == 1 and binary.sum() == 2
    with pytest.raises(ValueError):
        carbon_row(row)  # historical adapter contract stays unchanged


def test_new_adapter_does_not_accept_unknown_codes_or_bad_ratio():
    row = fixture()
    row["label+"][6] = 3
    with pytest.raises(ValueError, match="signed occupancy"):
        signed_occupancy_row(row)
    row = fixture()
    row["gene_ratio"] = 4 / 98304
    with pytest.raises(ValueError, match="gene_ratio"):
        signed_occupancy_row(row)
