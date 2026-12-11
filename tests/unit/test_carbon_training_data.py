import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from minimol import carbon_training_data as c


def row():
    # Synthetic contract fixture, not a measured biological example.
    plus, minus = np.zeros(98304, np.int8), np.zeros(98304, np.int8)
    plus[5] = -1
    minus[11] = 1
    return dict(
        sequence="A" * 98304,
        **{"label+": plus.tolist(), "label-": minus.tolist()},
        record_id="UNIT_CONTIG",
        taxaonomy=["unit"],
        topology="linear",
        mol_type="DNA",
        start=123,
        end=123 + 98304,
        gene_ratio=2 / 98304,
    )


def sft():
    return dict(
        messages=[
            dict(role="user", content="unit request"),
            dict(role="assistant", content="unit answer"),
            dict(role="user", content="unit followup"),
            dict(role="assistant", content="second answer"),
        ],
        domain="sequence_analysis",
        chat_template_kwargs=dict(tokenizer_kwargs=dict(auto_dna_tags=False)),
    )


def test_signed_cds_is_not_ignore_index_or_positive_only():
    codes, raw, binary, meta = c.carbon_row(row())
    assert raw.dtype == np.int8 and raw[0, 5] == -1
    assert binary.dtype == np.uint8 and binary[0, 5] == binary[1, 11] == 1
    assert binary.sum() == 2 and codes.shape == (98304,)
    assert meta["start"] == 123 and meta["record_id"] == "UNIT_CONTIG"


@pytest.mark.parametrize("change", ["coordinate", "ratio", "label", "sequence"])
def test_wrong_label_semantics_coordinates_or_input_fail(change):
    r = row()
    if change == "coordinate":
        r["end"] += 1
    elif change == "ratio":
        r["gene_ratio"] = 1 / 98304
    elif change == "label":
        r["label+"][4] = -100
    else:
        r["sequence"] = "R" + r["sequence"][1:]
    with pytest.raises(ValueError):
        c.carbon_row(r)


def test_sft_preserves_all_assistant_turns_and_template_settings():
    r = sft()
    value = c.sft_row(r)
    assert value == r
    assert sum(x["role"] == "assistant" for x in value["messages"]) == 2
    assert value["chat_template_kwargs"]["tokenizer_kwargs"]["auto_dna_tags"] is False
    r["messages"] = [dict(role="user", content="no supervised answer")]
    with pytest.raises(ValueError, match="assistant"):
        c.sft_row(r)


def test_bounded_cds_export_preserves_raw_arrays_metadata_and_outputs(tmp_path):
    source = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([row(), row()]), source)
    out = tmp_path / "prepared"
    report = c.export("carbon_a", source, out, max_rows=1)
    assert report["source_rows"] == 2 and report["selected_first_train_rows"] == 1
    assert not report["details"]["structural_training_ready"]
    assert not report["details"]["automatic_validation_split"]
    with np.load(out / "train.npz", allow_pickle=False) as d:
        assert d["labels_raw"][0, 0, 5] == -1 and d["labels_binary"][0, 0, 5] == 1
    assert json.loads((out / "rows.json").read_text())[0]["taxaonomy"] == ["unit"]
    with pytest.raises(FileExistsError):
        c.export("carbon_a", source, out)


def test_bounded_sft_export_is_not_an_independent_test(tmp_path):
    source = tmp_path / "sft.parquet"
    pq.write_table(pa.Table.from_pylist([sft(), sft()]), source)
    out = tmp_path / "prepared"
    r = c.export("finedna", source, out, max_rows=1)
    assert r["details"]["assistant_turns"] == 2
    assert not r["independent_test_created"] and not r["numerical_training_performed"]
    assert [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()] == [sft()]


def test_cli_rejects_non_train_receipt_before_loading_payload(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(dict(train_only=False, files=[])))
    with pytest.raises(SystemExit):
        c.main(["--receipt", str(receipt), "--kind", "carbon_a", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
