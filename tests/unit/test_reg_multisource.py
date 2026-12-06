import torch
from torch.nn import functional as F

from minimol.models.reg_expanded import ExpandedReg
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.reg_endtoend_finish import FullPointReg
from minimol.training.reg_multisource import AssayBank, assay_loss, estimate, update


def test_only_selected_assay_head_and_shared_encoder_receive_gradients():
    torch.manual_seed(8)
    model = AssayBank(ExpandedReg().encoder).eval()
    x = F.one_hot(torch.randint(0, 5, (2, 25)), 5).permute(0, 2, 1).float()
    for task, outputs in [('gosai', 3), ('sharpr', 4), ('lenti', 3)]:
        model.zero_grad(set_to_none=True)
        batch = {'x': x, 'y': torch.randn(2, outputs), 'y_mask': torch.ones(2, outputs).bool(),
                 'context': torch.tensor([0, 2]), 'target': torch.tensor([.3, -.5])}
        assay_loss(model(task, batch), batch, task).backward()
        assert model.encoder.stem.conv.weight.grad.abs().sum() > 0
        for name, head in model.heads.items():
            assert any(p.grad is not None for p in head.parameters()) == (name == task)


def test_context_macro_loss_ignores_unobserved_nan_and_balances_contexts():
    prediction = torch.zeros(3, 2, requires_grad=True)
    batch = {'y': torch.tensor([[1., 2.], [1., float('nan')], [1., float('nan')]]),
             'y_mask': torch.tensor([[1, 1], [1, 0], [1, 0]]).bool()}
    loss = assay_loss(prediction, batch, 'sharpr')
    torch.testing.assert_close(loss, torch.tensor(1.))  # mean(.5, 1.5)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[1:, 1].abs().sum() == 0


def test_insufficient_budget_never_shortens_pretraining_or_target_horizon():
    config = {'pretrain_traversals': 2, 'target_epochs': 4}
    args = (config, {'gosai': 4905, 'sharpr': 2356, 'lenti': 2424},
            {'gosai': .04, 'sharpr': .03, 'lenti': .04, 'target': .04}, 8.)
    denied, admitted = estimate(*args, 778), estimate(*args, 10000)
    assert denied['status'] == 'INSUFFICIENT_BUDGET'
    assert admitted['status'] == 'PASS'
    assert denied['pretrain_updates_per_arm'] == admitted['pretrain_updates_per_arm'] == 29430
    assert denied['target_updates_per_arm'] == admitted['target_updates_per_arm'] == 19620
    assert not denied['horizon_reduced_to_fit']


def test_auxiliary_training_exports_shared_encoder_without_altering_target_heads(tmp_path):
    torch.manual_seed(13)
    model = FullPointReg().eval()
    heads = {k: v.detach().clone() for k, v in model.state_dict().items()
             if not k.startswith('primary.encoder.')}
    stem = model.primary.encoder.stem.conv.weight.detach().clone()
    bank = AssayBank(model.primary.encoder).eval()
    optimizer = torch.optim.AdamW(bank.parameters(), lr=1e-4)
    x = F.one_hot(torch.randint(0, 5, (2, 25)), 5).permute(0, 2, 1).float()
    batch = {'x': x, 'y': torch.randn(2, 4), 'y_mask': torch.ones(2, 4).bool()}
    update(bank, optimizer, batch, 'sharpr')
    assert not torch.equal(stem, model.primary.encoder.stem.conv.weight)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in heads.items())
    path = tmp_path/'pretrained.pt'
    save_checkpoint(path, model, None, {'test_labels_used': False})
    exported = FullPointReg().eval()
    load_checkpoint(path, exported)
    with torch.no_grad():
        torch.testing.assert_close(exported(x)[0], model(x)[0], atol=1e-6, rtol=1e-6)
