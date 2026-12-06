import io

import pytest
import requests
import torch

from minimol import rna_castillo_inference as native
from minimol import rna_castillo_storage as storage
from minimol.research_rna_castillo_storage import select
from minimol.research_rna_context_headers import SIZE, HeaderReader, failure_type


@pytest.mark.parametrize("recipe", storage.RECIPES)
def test_fixed_precision_decode_preserves_fp32_auxiliary_parameters(recipe):
    state = native.Network().state_dict()
    encoded = storage.pack(state, recipe)
    decoded = storage.unpack(encoded)
    for name, value in state.items():
        if name.endswith(".weight") and value.ndim >= 2:
            if recipe == "fp16" or value.ndim == 2:
                assert encoded["state"][name].dtype == torch.float16
                torch.testing.assert_close(decoded[name], value.half().float(), atol=0, rtol=0)
            else:
                assert encoded["state"][name]["q"].dtype == torch.int8
                bound = encoded["state"][name]["scale"].reshape((-1, 1, 1)) / 2 + 1e-7
                assert ((decoded[name] - value).abs() <= bound).all()
        else:
            torch.testing.assert_close(value, decoded[name], atol=0, rtol=0)
    assert sum(v.numel() for v in decoded.values()) == 37153


@pytest.mark.parametrize("bad", ["recipe", "missing", "dtype", "nan", "overflow"])
def test_precision_codec_rejects_bad_states(bad):
    original = native.Network().state_dict()
    if bad == "overflow":
        original["head.1.weight"][0, 0] = 1e8
        with pytest.raises(ValueError, match="finite"):
            storage.pack(original, "fp16")
        return
    encoded = storage.pack(original, "fp16")
    if bad == "recipe":
        encoded["recipe"] = "int4"
    elif bad == "missing":
        del encoded["state"]["gates"]
    elif bad == "dtype":
        encoded["state"]["head.1.weight"] = original["head.1.weight"]
    elif bad == "nan":
        encoded["state"]["gates"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        storage.unpack(encoded)


def test_storage_selection_uses_all_gates_then_bytes_not_quality_search():
    candidates = {
        "fp16": dict(tensor_bytes=200, checks=dict(passed=True)),
        "q8conv_fp16head": dict(tensor_bytes=150, checks=dict(passed=False)),
    }
    assert select(candidates) == "fp16"
    candidates["q8conv_fp16head"]["checks"]["passed"] = True
    assert select(candidates) == "q8conv_fp16head"
    for row in candidates.values():
        row["checks"]["passed"] = False
    assert select(candidates) is None


def test_cached_zip_directory_never_requests_network_and_timeout_is_honest():
    class NoNetwork:
        def get(self, *a, **k):
            raise AssertionError("cached directory should stay offline")

    reader = HeaderReader(b"Z" * 65536, session=NoNetwork())
    reader.seek(SIZE - 22)
    assert reader.read(22) == b"Z" * 22
    assert reader.transferred == 0 and reader.cached_reads == 22
    assert reader.seek(-22, io.SEEK_END) == SIZE - 22
    try:
        try:
            raise requests.ReadTimeout("no response")
        except requests.ReadTimeout:
            raise ValueError("wrapped archive error")
    except ValueError as error:
        assert failure_type(error) == "NETWORK_TIMEOUT"


def test_incomplete_header_review_never_claims_data_ready(tmp_path, monkeypatch):
    import json

    from minimol import research_rna_context_headers as review
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(review, "WORKSPACE", tmp_path)
    (tmp_path / "tail.bin").write_bytes(b"Z" * 65536)
    metadata = dict(
        id=11398662,
        metadata=dict(license=dict(id="cc-by-4.0")),
        files=[
            dict(key="Source Data.zip", size=SIZE, checksum="md5:53b4291602b7bc0f4d04a7c017e1ab95")
        ],
    )
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    config = dict(
        schema="minimol_rna_context_header_protocol_v1",
        members=review.MEMBERS,
        transfer_budget=40000,
        pins={},
        metadata="metadata.json",
        tail="tail.bin",
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    result = review.review(path, tmp_path / "artifacts/review")
    assert result["status"] == "INCOMPLETE_NO_TRAINING_DATA"
    assert result["http_bytes"] == 0 and result["headers"] == {}
    assert not result["training_allowed_by_this_receipt"]
    assert not result["outcomes_numerically_decoded"]
    assert not result["fit_started"]
    assert sorted(p.name for p in (tmp_path / "artifacts/review").iterdir()) == [
        "protocol.json",
        "report.json",
    ]
