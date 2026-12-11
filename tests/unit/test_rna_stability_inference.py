import json

import pytest
import torch

from minimol import rna_stability_inference as inference


def test_context_and_payload_validation_precede_bundle_access(tmp_path):
    with pytest.raises(ValueError, match="context"):
        inference.predict(tmp_path, dict(context="HEK293T_hours", records=[]))
    with pytest.raises(ValueError, match="splice"):
        inference.predict(
            tmp_path, dict(context="saluki_human_pc1", records=[dict(utr5="", cds="ATG", utr3="")])
        )


def test_native_bundle_both_contexts_and_tamper_detection(tmp_path):
    for seed in [11, 29, 47]:
        torch.save(inference.native.Network().state_dict(), tmp_path / f"seed{seed}.pt")
    state = dict(
        mean=[[0.0] * 130] * 2,
        scale=[[1.0] * 130] * 2,
        target_mean=[0.0, 0.0],
        target_scale=[1.0, 1.0],
    )
    (tmp_path / "normalization.json").write_text(json.dumps(state))
    for name in ["MODEL_CARD.md", "SOURCE_NOTICE.md", "LICENSE-WEIGHTS"]:
        (tmp_path / name).write_text("unit fixture, not evidence")
    m = dict(
        schema="minimol_rna_stability_bundle_v1",
        seeds=[11, 29, 47],
        contexts=inference.native.CONTEXTS,
        runtime_sha256={
            "inference": inference.lab_runtime.sha(inference.__file__),
            "network": inference.lab_runtime.sha(inference.native.__file__),
            "regions": inference.lab_runtime.sha(inference.mrna_runtime.__file__),
            "numeric": inference.lab_runtime.sha(inference.lab_runtime.__file__),
        },
        files={p.name: inference.lab_runtime.sha(p) for p in tmp_path.iterdir()},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    record = dict(utr5="", cds="ATG", utr3="", splice=[0, 0, 0])
    for context in inference.native.CONTEXTS:
        values = inference.predict(tmp_path, dict(context=context, records=[record]))
        assert values[0]["units"] == context and values[0]["model_count"] == 3
        json.dumps(values, allow_nan=False)
    (tmp_path / "seed11.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        inference.predict(tmp_path, dict(context="saluki_human_pc1", records=[record]))
