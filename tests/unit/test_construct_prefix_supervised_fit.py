import time

import torch

from minimol.training.construct_prefix_supervised_fit import fit_head


def test_fixed_feature_fit_preserves_best_and_accounts_updates():
    torch.manual_seed(11)
    head = torch.nn.Sequential(torch.nn.Linear(576, 32), torch.nn.GELU(), torch.nn.Linear(32, 3))
    torch.nn.init.zeros_(head[-1].weight)
    torch.nn.init.zeros_(head[-1].bias)
    features = torch.randn(24, 576)
    y = torch.tensor([-0.2, 0.7, 2.5]).repeat_interleave(8)[:, None].repeat(1, 3)
    data = {"features": features, "base_mu": torch.zeros(24, 3), "teacher_mu": y, "y": y}
    config = {"head_lr": 0.01, "seed": 11, "head_batch_size": 8, "head_epochs": 2}
    report = fit_head(head, data, data, config, time.monotonic() + 120)
    assert report["status"] == "COMPLETED" and report["epochs"] == 2 and report["steps"] == 6
    assert report["best"]["mae"] < report["initial"]["mae"]
    assert torch.isfinite(head(features)).all()


def test_deadline_cut_does_not_claim_complete_fit():
    torch.manual_seed(11)
    head = torch.nn.Linear(576, 3)
    values = torch.zeros(3, 3)
    data = {"features": torch.zeros(3, 576), "base_mu": values, "teacher_mu": values, "y": values}
    report = fit_head(
        head,
        data,
        data,
        {"head_lr": 0.001, "seed": 11, "head_batch_size": 3, "head_epochs": 2},
        time.monotonic(),
    )
    assert report["status"] == "INCOMPLETE" and report["steps"] == 0


def test_teacher_targets_cannot_change_supervised_updates():
    import copy

    torch.manual_seed(17)
    first = torch.nn.Sequential(torch.nn.Linear(576, 32), torch.nn.GELU(), torch.nn.Linear(32, 3))
    second = copy.deepcopy(first)
    y = torch.tensor([-0.2, 0.7, 2.5]).repeat_interleave(3)[:, None].repeat(1, 3)
    data = {
        "features": torch.randn(9, 576),
        "base_mu": torch.zeros(9, 3),
        "teacher_mu": y.clone(),
        "y": y,
    }
    config = {"head_lr": 0.001, "seed": 11, "head_batch_size": 3, "head_epochs": 2}
    fit_head(first, data, data, config, time.monotonic() + 120)
    altered = dict(data, teacher_mu=data["teacher_mu"] + 1000.0)
    fit_head(second, altered, altered, config, time.monotonic() + 120)
    assert all(
        torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )
