import torch
from torch.nn import functional as F

from minimol.models.reg_million import MillionReg
from minimol.training.reg_assay_objectives import masked_l1_assay_kl


def test_strict_count_and_nonzero_head_backward():
    model = MillionReg().eval()
    assert sum(p.numel() for p in model.parameters()) == 960954
    with torch.no_grad():
        model.head[-1].weight.normal_(0, .1)
    mu, scale = model(torch.randn(2, 5, 32))
    (mu.square().mean()+scale.mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_masked_l1kl_matches_author_math_on_complete_assays():
    pred = torch.tensor([[.1, .3, 1.], [1., -.5, .2]], requires_grad=True)
    target = torch.tensor([[0., .5, .7], [.8, -.1, .3]])
    expected = (F.l1_loss(pred, target)+5*F.kl_div(F.log_softmax(pred, -1),
        F.log_softmax(target, -1), reduction='batchmean', log_target=True)/3)/6
    actual = masked_l1_assay_kl(pred, target, torch.ones_like(pred, dtype=torch.bool))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(pred.grad).all()


def test_missing_labels_never_enter_assay_kl():
    pred = torch.tensor([[.1, .2, .3], [.4, .5, .6]], requires_grad=True)
    target = torch.tensor([[.3, float('nan'), .7], [float('nan')]*3])
    mask = torch.tensor([[True, False, True], [False]*3])
    actual = masked_l1_assay_kl(pred, target, mask)
    torch.testing.assert_close(actual, ((pred[0, 0]-.3).abs()+(pred[0, 2]-.7).abs())/2/6)
    actual.backward()
    assert pred.grad[0, 1] == 0 and (pred.grad[1] == 0).all()
    zero = masked_l1_assay_kl(pred, target, torch.zeros_like(mask))
    assert zero == 0


def test_million_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_length_train import grouped_loader
    from minimol.training.reg_million_engine import train_million_recipe
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_million_recipe('assay_positional_rc', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 960954
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'million_reg_v1'
    assert metadata['channels'] == 152
