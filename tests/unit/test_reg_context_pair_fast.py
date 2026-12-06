import torch
from torch import nn

from minimol.models.reg_construct_window import WindowConstructReg
from minimol.reg_context_pair_fast_runtime import batched_construct_mean


def test_batched_views_match_sequential_for_native_lengths_and_require_eval():
    import pytest

    torch.manual_seed(83)
    model = WindowConstructReg(flanks=["A"*300, "T"*300], window_bp=600).eval()
    # Exercise nonconstant input-sensitive outputs rather than zero-head equality.
    for head in model.heads:
        nn.init.normal_(head[-1].weight, std=0.1)
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (4, 200)), 5).float().transpose(1, 2)
    mask = torch.arange(200)[None] < torch.tensor([1, 73, 199, 200])[:, None]
    with torch.no_grad():
        expected = model(x, mask)
        actual = batched_construct_mean(model, x, mask)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    model.train()
    with pytest.raises(ValueError, match="eval"):
        batched_construct_mean(model, x, mask)
