import torch

from minimol.models.reg_cell import CellReg
from minimol.models.reg_gated import GatedReg


def test_identity_and_cell_isolation():
    torch.manual_seed(11)
    base = GatedReg().eval()
    torch.manual_seed(11)
    model = CellReg().eval()
    with torch.no_grad():
        base.head.out.weight.normal_(0, .1)
        base.scale_head.out.weight.normal_(0, .1)
        model.load_state_dict(base.state_dict(), strict=False)
    x = torch.randn(2, 5, 17)
    mask = torch.arange(17)[None] < torch.tensor([9, 17])[:, None]
    before = model(x, mask)
    for a, b in zip(before, base(x, mask)):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    with torch.no_grad():
        model.adapters[0][0].up.weight.normal_(0, .1)
    after = model(x, mask)
    assert not torch.allclose(before[0][:, 0], after[0][:, 0])
    for a, b in zip(before, after):
        torch.testing.assert_close(a[:, 1:], b[:, 1:])
    sum(v.square().mean() for v in after).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 943983


def test_cell_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_cell_engine import train_cell_recipe
    from minimol.training.reg_length_train import grouped_loader
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_cell_recipe('cell_positional', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 943983
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'cell_reg_v1'
    assert metadata['channels'] == 144
