import numpy as np
import pytest
import torch
from test_research_rna_masked import dataset as dataset

from minimol import research_rna_grouped as grouped
from minimol import research_rna_masked as masked
from minimol import research_rna_readout as readout
from minimol.hub.core import read_json, write_json


def test_masked_groupnorm_matches_unpadded_pytorch_and_masks_nan_gradients():
    masked.setup("cpu")
    torch.manual_seed(11)
    layer = grouped.MaskedGroupNorm()
    x = torch.randn(2, 32, 100, requires_grad=True)
    mask = torch.ones(2, 1, 100, dtype=torch.bool)
    mask[0, :, :75] = False
    y = layer(x, mask)
    assert torch.allclose(y[0, :, -25:], layer.norm(x[0:1, :, -25:])[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(y[1], layer.norm(x[1:])[0], atol=1e-6, rtol=1e-6)
    dirty = x.detach().clone()
    dirty[~mask.expand_as(x)] = float("nan")
    assert torch.equal(y, layer(dirty, mask))
    y.square().sum().backward()
    assert x.grad[~mask.expand_as(x)].abs().sum() == 0


def test_same_weights_rng_parameter_count_and_full_model_padding_invariance():
    torch.manual_seed(11)
    a = readout.network("projected16")
    state = torch.get_rng_state()
    torch.manual_seed(11)
    b = grouped.network("grouped16").eval()
    assert torch.equal(state, torch.get_rng_state())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert sum(w.numel() for w in b.parameters()) == 31681
    x, m = masked.tensors(["A" * 25, "ACGT" * 25], "cpu")
    bad = x.clone()
    bad[~m.expand_as(x)] = float("nan")
    assert torch.equal(b(x, m), b(bad, m))
    for epoch in range(1, 31):
        assert grouped.learning_rate(epoch) == masked.learning_rate(epoch)
    assert grouped.learning_rate(31) == grouped.learning_rate(90) == 0.00005


def test_grouped_resume_exact_and_native_reload(dataset, monkeypatch):
    import pandas as pd

    _, workspace, config = dataset
    old = config("masked_gated", 29)
    cfg = old.with_name("grouped.json")
    write_json(
        cfg,
        read_json(old)
        | dict(schema_version="minimol_rna_grouped_experiment_v1", family="grouped16", epochs=90),
    )
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    a = workspace / "artifacts/full"
    r = grouped.train(cfg, a, seconds=25)
    b = workspace / "artifacts/partial"
    grouped.train(cfg, b, seconds=25, epoch_budget=40)
    c = workspace / "artifacts/resumed"
    s = grouped.train(cfg, c, seconds=25, resume=b / "checkpoint.pt")
    assert r["completed_epochs"] == s["completed_epochs"] == 90 and r["history"] == s["history"]
    x = torch.load(a / "model.pt", weights_only=True)
    y = torch.load(c / "model.pt", weights_only=True)
    assert all(torch.equal(x[k], y[k]) for k in x)
    assert grouped.verify(c)["max_prediction_difference"] == 0
    assert np.isfinite(r["validation"]["mae"])
    (c / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        grouped.runtime(c)
