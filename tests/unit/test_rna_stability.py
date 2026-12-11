import json

import numpy as np
import pandas as pd
import pytest
import torch

from minimol import research_rna_stability as study
from minimol import rna_stability_runtime as runtime


def test_annotation_features_preserve_codon_frame_and_splice_region():
    record = dict(utr5="AAA", cds="ATGCCC", utr3="TTT")
    track = np.zeros(12, np.int8)
    track[4] = 1
    maps, mask, numeric = runtime.encode([record], [track])
    assert maps.shape == (1, 3, 64, 16)
    extra = numeric[0, 18:]
    assert extra[:16].sum() == 0 and extra[32:48].sum() == 0
    assert extra[16:32].sum() == 1
    assert extra[48 + 14] == 0.5  # ATG, first annotated frame
    assert extra[48 + 21] == 0.5  # CCC
    assert extra[48:].sum() == 1
    with pytest.raises(ValueError, match="binary splice"):
        runtime.encode([record], [np.zeros(11)])
    with pytest.raises(ValueError, match="context"):
        runtime.context_ids(["unknown_cell"])
    net = runtime.Network().eval()
    with torch.inference_mode():
        prediction = net(
            torch.from_numpy(maps),
            torch.from_numpy(mask),
            torch.from_numpy(numeric),
            torch.tensor([0]),
        )
    assert torch.isfinite(prediction).all()
    assert sum(p.numel() for p in net.parameters()) < 30000


def test_joint_species_gene_and_region_firewall_is_transitive():
    records = [dict(utr5="", cds=x, utr3="") for x in ["ATG", "CCC", "GGG", "TTT"]]
    records[2]["utr3"] = "AAA"
    records[3]["utr3"] = "AAA"
    g = study.groups(records, ["Actb", "ACTB", "actb", "different"])
    assert len(set(g)) == 1
    g = study.groups(records, ["a", "b", "c", "d"])
    assert g[0] != g[1] and g[2] == g[3]


def test_development_label_loader_never_views_nonfinite_test_symbols(tmp_path):
    for task, values in enumerate([[3.0, np.nan], [5.0, np.nan]]):
        bits = np.array(values, np.float32).view(np.uint32)
        np.savez(tmp_path / f"sealed{task}.npz", bits=bits, valid=np.ones(2, bool))
    f = pd.DataFrame(
        dict(
            task=[1, 0, 0, 1], source_row=[0, 1, 0, 1], role=["validation", "test", "train", "test"]
        )
    )
    assert study.labels(tmp_path, f, "train").tolist() == [3.0]
    assert study.labels(tmp_path, f, "validation").tolist() == [5.0]
    with pytest.raises(ValueError, match="cannot decode test"):
        study.labels(tmp_path, f, "test")


def test_per_species_prediction_normalization_uses_known_context():
    maps, mask, numeric = runtime.encode(
        [dict(utr5="", cds="ATG", utr3="")] * 2, [np.zeros(3, np.int8)] * 2
    )
    state = dict(
        mean=np.zeros((2, 130)).tolist(),
        scale=np.ones((2, 130)).tolist(),
        target_mean=[10.0, 20.0],
        target_scale=[1.0, 2.0],
    )
    net = runtime.Network()
    for parameter in net.parameters():
        parameter.data.zero_()
    y = runtime.predict(net, maps, mask, numeric, np.array([0, 1]), state)
    assert y.tolist() == [10.0, 20.0]
    json.dumps(y.tolist(), allow_nan=False)
