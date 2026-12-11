import json

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import mrna_runtime as native
from minimol import research_mrna_context as research


def test_full_region_feature_counts_and_zero_length_masks():
    records = [dict(utr5="", cds="ATGAAA", utr3="C" * 1000)]
    maps, mask, num = native.encode(records)
    assert maps.shape == (1, 3, 64, 16) and num.shape == (1, 18)
    assert not mask[0, 0].any() and mask[0, 2].all()
    assert np.allclose(maps[0, 2, 21], 1.0)  # CCC -> 1*16+1*4+1
    assert num[0, 12] == pytest.approx(np.log1p(1000))
    net = native.Network().eval()
    with torch.inference_mode():
        output = net(torch.from_numpy(maps), torch.from_numpy(mask), torch.from_numpy(num))
    assert torch.isfinite(output).all()
    assert sum(p.numel() for p in net.parameters()) <= 250000
    with pytest.raises(ValueError):
        native.encode([dict(utr5="AAU", cds="ATG", utr3="")])


def test_joint_split_keeps_genes_and_regions_together_but_ignores_empty_utr():
    frame = pd.DataFrame(dict(gene=["a", "a", "b", "c", "d"], source_row=[1, 2, 3, 4, 5]))
    records = [dict(utr5="", cds="ATG" + x, utr3="") for x in ["AAA", "CCC", "GGG", "TTT", "ACA"]]
    records[2]["cds"] = records[1]["cds"]
    groups, roles = research.split(frame, records)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[4] and groups[3] != groups[0]
    assert len(set(roles[:3])) == 1
    frame.loc[0, "gene"] = "DPM1"
    _, forced = research.split(frame, records)
    assert set(forced[:3]) == {"train"}


def test_training_loader_refuses_test_float_targets(tmp_path):
    with pytest.raises(ValueError, match="heldout"):
        research.labels(tmp_path, pd.DataFrame(), "test")


def test_bundle_runtime_rejects_context_override_and_mutation(tmp_path):
    for seed in [11, 29, 47]:
        torch.save(native.Network().state_dict(), tmp_path / f"seed{seed}.pt")
    state = dict(
        numeric_mean=[0.0] * 18,
        numeric_scale=[1.0] * 18,
        target_mean=4.0,
        target_scale=1.0,
        fit_split="train",
    )
    (tmp_path / "normalization.json").write_text(json.dumps(state))
    for name in ["MODEL_CARD.md", "LICENSE-WEIGHTS", "SOURCE_NOTICE.md"]:
        (tmp_path / name).write_text("unit fixture, not scientific evidence")
    manifest = dict(
        schema="minimol_mrna_region_bundle_v1",
        runtime_sha256=native.lab_runtime.sha(native.__file__),
        seeds=[11, 29, 47],
        files={p.name: native.lab_runtime.sha(p) for p in tmp_path.iterdir()},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    payload = dict(context=dict(native.CONTEXT), records=[dict(utr5="", cds="ATGAAA", utr3="CCC")])
    assert len(native.predict(tmp_path, payload)) == 1
    with pytest.raises(ValueError, match="context"):
        native.predict(tmp_path, dict(payload, context={"cell": "HEK293T"}))
    (tmp_path / "seed11.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        native.predict(tmp_path, payload)


def test_paired_group_interval_and_fixed_control():
    y = np.arange(300, dtype=float)
    groups = np.arange(300)
    values = dict(ensemble=y + 0.1, linear=y + 1.0, constant=y + 2.0)
    result = research.score(y, values, groups, "linear")
    assert result["quality_gate_pass"]
    assert result["paired_group_ci95"][1] < 0
