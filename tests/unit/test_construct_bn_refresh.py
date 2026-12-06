import pytest
import torch
from torch import nn

from minimol.training.construct_bn_refresh import refresh_batchnorm


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(5, momentum=.17)
        self.dropout = nn.Dropout(.9)

    def forward(self, x, pad_mask=None):
        assert not self.training and not self.dropout.training
        return self.dropout(self.bn(x))


def test_refresh_uses_only_inputs_preserves_parameters_and_restores_modes():
    model = Model().train()
    before = {k: p.clone() for k, p in model.named_parameters()}
    batch = {'x':torch.full((4,5,20), 3.), 'pad_mask':torch.ones(4,20,dtype=torch.bool),
             'full_length_batch':True, 'y_raw':object(), 'y_mask':object()}
    assert refresh_batchnorm(model, [batch,batch], torch.device('cpu')) == 8
    torch.testing.assert_close(model.bn.running_mean, torch.full((5,),3.))
    assert model.training and model.dropout.training and model.bn.training
    assert model.bn.momentum == .17 and model.bn.num_batches_tracked == 2
    assert all(torch.equal(p,before[k]) for k,p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())


def test_refresh_rejects_empty_inputs_and_restores_eval_mode():
    model = Model().eval()
    with pytest.raises(ValueError, match='nonempty'):
        refresh_batchnorm(model, [], torch.device('cpu'))
    assert not model.training and not model.bn.training
    assert model.bn.momentum == .17
