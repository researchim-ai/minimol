import copy

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.models.reg_own_joint import OwnJointReg, gradient_evidence
from minimol.reg_own_joint_runtime import load_own_joint
from minimol.tracking import sha256_file
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_readout_probe import ResidualReadout


def test_both_real_encoders_receive_gradients_and_export_needs_only_own_file(tmp_path, monkeypatch):
    base = OwnRegEnsemble(
        ConstructRegV2(flanks=["A" * 300, "T" * 300]), ResidualReadout(ExpandedReg(), "summary")
    ).eval()
    torch.nn.init.normal_(base.expanded.primary.head.out.weight, std=0.01)
    original = copy.deepcopy(base)
    model = OwnJointReg(base).eval()
    rng = np.random.default_rng(7)
    arrays = dict(
        codes=rng.integers(0, 5, (3, 200), dtype=np.uint8),
        lengths=np.array([200, 73, 150]),
        y=np.full((3, 3), 0.3),
        mask=np.ones((3, 3), bool),
    )
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    a, _, _, _ = predict(original, arrays, scaler, torch.device("cpu"), 128)
    b, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    batch = next(iter(make_loader(arrays, scaler, batch_size=3)))
    loss = (forward_batch(model, batch) - batch["y_raw"]).square().mean()
    loss.backward()
    evidence = gradient_evidence(model)
    assert all(v > 0 for v in evidence.values())
    assert all(p.grad is None for p in model.base.expanded.primary.scale_head.parameters())
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.001)
    optimizer.step()
    path = tmp_path / "joint.pt"
    metadata = dict(
        model_family="own_joint_cross_v1",
        parameters=model.parameter_count,
        width=32,
        hidden=64,
        published_malinois_component=False,
        foreign_teacher_in_this_run=False,
        test_labels_used=False,
    )
    torch.save(dict(model_state=model.state_dict(), metadata=metadata), path)
    import minimol.models.construct_reg_v2 as construct

    monkeypatch.setattr(
        construct,
        "reporter_flanks",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("external flanks")),
    )
    loaded, _ = load_own_joint(path, sha256_file(path))
    a, _, _, _ = predict(model, arrays, scaler, torch.device("cpu"), 128)
    b, _, _, _ = predict(loaded, arrays, scaler, torch.device("cpu"), 128)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
