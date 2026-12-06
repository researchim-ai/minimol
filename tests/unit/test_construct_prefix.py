import torch

from minimol.models.construct_prefix import ConstructPrefixReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.reg_gated import GatedReg


def fixture():
    torch.manual_seed(11)
    base = ConstructRegV2(flanks=["ACGT" * 75, "TGCA" * 75]).eval()
    donor = GatedReg().encoder.eval()
    return ConstructPrefixReg(base, donor)


def test_exact_parent_preservation_all_parameter_count_and_no_donor_alias():
    model = fixture().eval()
    assert model.parameter_count == 2039033
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 18563
    x = torch.nn.functional.one_hot(torch.randint(0, 5, (3, 200)), 5).permute(0, 2, 1).float()
    mask = torch.arange(200)[None] < torch.tensor([200, 103, 1])[:, None]
    assert torch.equal(model(x, mask), model.base(x, mask))
    assert torch.isfinite(model.prefix_features(x, mask)).all()


def test_learning_only_updates_correction_and_train_mode_keeps_backbones_fixed():
    model = fixture().train()
    assert model.correction.training and not model.base.training and not model.block.training
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (4, 200)), 5).permute(0, 2, 1).float()
    before = {
        k: v.clone() for k, v in model.state_dict().items() if not k.startswith("correction.")
    }
    optimizer = torch.optim.AdamW(model.correction.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        loss = (model(x) - 1.0).square().mean()
        loss.backward()
        optimizer.step()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert model.correction[-1].weight.abs().sum() > 0


def test_cached_feature_and_reloaded_inference_parity():
    model = fixture().eval()
    with torch.no_grad():
        model.correction[-1].weight.normal_(std=0.01)
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 200)), 5).permute(0, 2, 1).float()
    features = model.prefix_features(x)
    cached = model.base(x) + model.correction(features)
    restored = fixture().eval()
    restored.load_state_dict(model.state_dict())
    assert torch.equal(model(x), cached)
    assert torch.equal(model(x), restored(x))
