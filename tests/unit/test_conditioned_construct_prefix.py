import torch

from minimol.models.construct_conditioned_prefix import ConditionedConstructPrefixReg
from minimol.models.construct_prefix import ConstructPrefixReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.reg_gated import GatedReg


def test_conditioning_preserves_fitted_prefix_and_uses_96_more_parameters():
    torch.manual_seed(11)
    prefix = ConstructPrefixReg(
        ConstructRegV2(flanks=["ACGT" * 75, "TGCA" * 75]), GatedReg().encoder
    ).eval()
    with torch.no_grad():
        prefix.correction[-1].weight.normal_(std=0.01)
    model = ConditionedConstructPrefixReg(prefix).eval()
    assert model.parameter_count == 2039129
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 18659
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 200)), 5).permute(0, 2, 1).float()
    assert torch.equal(model(x), prefix(x))
    model.train()
    assert not model.prefix.base.training and not model.prefix.stem.training
    model(x).sum().backward()
    assert torch.isfinite(model.context.weight.grad).all()
    assert model.context.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in prefix.parameters())
