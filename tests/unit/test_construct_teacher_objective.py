import numpy as np
import pytest
import torch

from minimol.training.construct_distillation import objective as previous_objective
from minimol.training.construct_teacher_objective import objective


def test_new_loss_can_follow_teacher_where_old_bounded_term_cannot_overrule_mae():
    old = torch.tensor([[.5]],requires_grad=True)
    new = old.detach().clone().requires_grad_()
    batch = {'y_raw':torch.tensor([[0.]]),'teacher_mu':torch.tensor([[1.]],requires_grad=True),
             'y_mask':torch.ones(1,1)}
    previous_objective(old,batch,.5).backward()
    objective(new,batch).backward()
    assert old.grad.item()>0  # Gradient descent moves toward measured y=0.
    assert new.grad.item()<0  # New loss can move toward teacher=1.
    assert batch['teacher_mu'].grad is None


def test_pointwise_optima_expose_old_objective_limitation_without_network_claims():
    x = torch.linspace(-1,2,3001).reshape(-1,1)
    batch = {'y_raw':torch.zeros_like(x),'teacher_mu':torch.ones_like(x),'y_mask':torch.ones_like(x)}
    old = x.abs()+.5*torch.nn.functional.smooth_l1_loss(x,batch['teacher_mu'],beta=.25,reduction='none')
    new = (x-1).square()+.1*torch.nn.functional.smooth_l1_loss(x,batch['y_raw'],beta=.5,reduction='none')
    assert float(x[old.argmin()])==pytest.approx(0,abs=1e-6)
    assert float(x[new.argmin()])==pytest.approx(.95,abs=.001)
    # A shared network still couples examples: this is a pointwise result only.


def test_teacher_loss_obeys_masks_and_finite_gradients():
    p = torch.tensor([[.5,1000.,.3]],requires_grad=True)
    batch = {'y_raw':torch.zeros_like(p),'teacher_mu':torch.ones_like(p),
             'y_mask':torch.tensor([[1.,0.,1.]])}
    loss = objective(p,batch)
    loss.backward()
    assert np.isfinite(loss.item())
    assert p.grad[0,1]==0 and bool(torch.isfinite(p.grad).all())
