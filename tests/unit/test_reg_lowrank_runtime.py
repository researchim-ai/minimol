import pytest
import torch

from minimol.models.activation_lowrank import LowRankAffine, MeanOnlyReadout, eligible, replace
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.reg_ensemble_runtime import encode_sequences
from minimol.reg_lowrank_runtime import load_lowrank
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout


def test_standalone_load_needs_no_teacher_checkpoint_and_preserves_all_weights(tmp_path):
    torch.manual_seed(3)
    model = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]),
        MeanOnlyReadout(ResidualReadout(ExpandedReg(), "summary")),
    ).eval()
    specs = []
    for name, module in eligible(model).items():
        out, incoming = module.weight.shape[:2]
        pointwise = module.weight.ndim == 3
        replace(model, name, LowRankAffine(incoming, out, 8, pointwise))
        specs.append(
            {"name": name, "outgoing": out, "incoming": incoming, "rank": 8, "pointwise": pointwise}
        )
    path = tmp_path / "model.pt"
    count = sum(p.numel() for p in model.parameters())
    blob = {
        "model_state": model.state_dict(),
        "specs": specs,
        "metadata": {
            "model_family": "own_ensemble_activation_lowrank_v1",
            "test_labels_used": False,
            "parameters": count,
        },
    }
    torch.save(blob, path)
    loaded, _ = load_lowrank(path, sha256_file(path))
    assert loaded.parameter_count == count < 2_053_591
    assert all(
        torch.equal(value, loaded.state_dict()[key]) for key, value in model.state_dict().items()
    )
    x, mask = encode_sequences(["ACGTN", "G" * 200])
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, mask), model(x, mask), atol=1e-7, rtol=1e-6)
    blob["specs"].append(blob["specs"][0])
    torch.save(blob, path)
    with pytest.raises(ValueError, match="duplicate"):
        load_lowrank(path, sha256_file(path))


def test_checksum_is_checked_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "untrusted.pt"
    path.write_bytes(b"not a checkpoint")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("deserialized before SHA check"))
    with pytest.raises(ValueError, match="before deserialization"):
        load_lowrank(path, "0" * 64)
