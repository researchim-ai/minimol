import pytest
import torch
from torch import nn

from minimol.training.construct_rc_objective import paired_rc_objective


class PairedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))

    def construct(self,x,mask):
        return x

    def reverse_construct(self,x):
        return -x

    def forward_construct(self,x):
        return self.weight*x[:,0,:3]


def test_paired_objective_supervises_both_views_and_regularizes_disagreement():
    model = PairedModel()
    batch = {'x':torch.ones(2,1,3), 'pad_mask':None, 'full_length_batch':True,
             'y_raw':torch.zeros(2,3), 'y_mask':torch.ones(2,3)}
    assert paired_rc_objective(model,batch,0).item() == pytest.approx(1.)
    loss = paired_rc_objective(model,batch,.1)
    assert loss.item() == pytest.approx(1.1875)
    loss.backward()
    assert model.weight.grad.item() > 1.
    with pytest.raises(ValueError,match='nonnegative'):
        paired_rc_objective(model,batch,-1)


def test_paired_objective_mask_excludes_missing_labels_from_both_terms():
    batch = {'x':torch.tensor([[[1.,1000.,1000.]]]), 'pad_mask':None, 'full_length_batch':True,
             'y_raw':torch.zeros(1,3), 'y_mask':torch.tensor([[1.,0.,0.]])}
    assert paired_rc_objective(PairedModel(),batch,.1).item() == pytest.approx(1.1875)
