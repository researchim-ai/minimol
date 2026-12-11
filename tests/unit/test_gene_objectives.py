import math

import pytest
import torch

from minimol.gene_objectives import binary_cds_loss, proper_score_key


def test_dice_changes_probability_optimum_for_uninformative_constant_predictor():
    target = torch.zeros(1, 2, 100)
    target[:, :, :10] = 1
    known = torch.ones(1, 100, dtype=torch.bool)
    logit = torch.tensor(math.log(0.1 / 0.9), requires_grad=True)
    binary_cds_loss(logit.expand_as(target), target, known).backward()
    assert abs(float(logit.grad)) < 1e-6
    logit.grad = None
    binary_cds_loss(logit.expand_as(target), target, known, 0.25).backward()
    assert float(logit.grad) < -0.001  # additional gradient raises p above the true0.1 prior


def test_unknown_targets_do_not_change_loss_and_receive_no_gradient():
    logits = torch.randn(1, 2, 8, requires_grad=True)
    target = torch.zeros_like(logits)
    known = torch.tensor([[False, False, True, True, True, True, False, False]])
    a = binary_cds_loss(logits, target, known, 0.25)
    changed = target.clone()
    changed[:, :, :2] = 1
    changed[:, :, -2:] = 1
    torch.testing.assert_close(a, binary_cds_loss(logits, changed, known, 0.25), atol=0, rtol=0)
    a.backward()
    assert torch.count_nonzero(logits.grad[:, :, :2]) == 0
    assert torch.count_nonzero(logits.grad[:, :, -2:]) == 0


def test_proper_score_selection_rejects_recall_collapse_despite_lower_brier():
    parent = {g: dict(macro_f1=0.5, macro_brier=0.12) for g in ["coccidioides", "mycena"]}
    improved = {g: dict(macro_f1=0.495, macro_brier=0.10) for g in parent}
    assert proper_score_key(improved, parent) > proper_score_key(parent, parent)
    improved["mycena"]["macro_brier"] = 0.13
    assert proper_score_key(improved, parent) is None
    improved["mycena"]["macro_brier"] = 0.10
    improved["mycena"]["macro_f1"] = 0.3
    assert proper_score_key(improved, parent) is None
    with pytest.raises(ValueError):
        proper_score_key(dict(mycena=parent["mycena"]), parent)
