import pytest
import torch
from test_research_rna_masked import dataset as dataset

from minimol import research_rna_development as source
from minimol import research_rna_masked as masked
from minimol import research_rna_pretrained as transfer
from minimol.hub.core import read_json, write_json


@pytest.mark.parametrize(
    "family,architecture,count",
    [("gated63k", "gated37k", 62753), ("reference", "optimus_style", 714681)],
)
def test_source_mapping_preserves_standardized50nt_function(
    family, architecture, count, monkeypatch
):
    masked.setup("cpu")
    torch.manual_seed(11)
    old = source.network(architecture).eval()
    monkeypatch.setattr(transfer, "load_source", lambda *args: (old.state_dict(), {}))
    new = transfer.network(family, "unused", "0" * 64, 11).eval()
    assert sum(p.numel() for p in new.parameters()) == count
    x, m = masked.tensors(["ACGT" * 12 + "AA", "A" * 50], "cpu")
    with torch.no_grad():
        a = old(x[:, :, -50:])
        b = new(x, m)
    assert torch.allclose(a, b, atol=2e-6, rtol=0)
    dirty = x.clone()
    dirty[~m.expand_as(x)] = float("nan")
    assert torch.equal(new(x, m), new(dirty, m))


def test_transfer90_resume_and_train_scaler_no_heldout_targets(dataset, monkeypatch):
    import pandas as pd

    _, workspace, config = dataset
    torch.manual_seed(11)
    old = source.network("gated37k")
    monkeypatch.setattr(transfer, "load_source", lambda *args: (old.state_dict(), {}))
    c = config("masked_gated")
    cfg = c.with_name("transfer.json")
    write_json(
        cfg,
        read_json(c)
        | dict(
            schema_version="minimol_rna_pretrained_experiment_v1",
            family="gated63k",
            epochs=90,
            source="unused",
            source_report_sha256="0" * 64,
        ),
    )
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert not path.name.endswith("_labels.parquet")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    full = workspace / "artifacts/full"
    r = transfer.train(cfg, full, seconds=25)
    partial = workspace / "artifacts/partial"
    transfer.train(cfg, partial, seconds=25, epoch_budget=40)
    resumed = workspace / "artifacts/resumed"
    s = transfer.train(cfg, resumed, seconds=25, resume=partial / "checkpoint.pt")
    assert r["completed_epochs"] == s["completed_epochs"] == 90 and r["history"] == s["history"]
    a = torch.load(full / "model.pt", weights_only=True)
    b = torch.load(resumed / "model.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert transfer.verify(resumed)["max_prediction_difference"] == 0
