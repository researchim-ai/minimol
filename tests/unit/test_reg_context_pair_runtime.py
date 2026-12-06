import pytest
import torch
from torch import nn

from minimol.reg_context_pair_runtime import OwnContextPair, load_context_pair, pair_from_blob


class Branch(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value, dtype=torch.float32))

    def forward(self, x, pad_mask=None):
        n = pad_mask.sum(1) if pad_mask is not None else x.new_full((len(x),), x.shape[-1])
        return self.value * n[:, None].expand(-1, 3)


def test_fixed_pair_preserves_native_mask_and_gradients():
    model = OwnContextPair(Branch(2), Branch(4))
    x = torch.zeros(2, 5, 200)
    mask = torch.arange(200)[None] < torch.tensor([73, 200])[:, None]
    out = model(x, mask)
    torch.testing.assert_close(out[:, 0], torch.tensor([219., 600.]))
    out.sum().backward()
    assert model.compact.value.grad > 0 and model.expert.value.grad > 0


def test_pair_rejects_unqualified_or_test_selected_metadata():
    good = dict(model_family="own_context_pair_selfcontained_v1", published_malinois_component=False,
                test_labels_used=False, weights=[0.5, 0.5], validation_gates_passed=True)
    for key, value in [("test_labels_used", True), ("validation_gates_passed", False),
                       ("weights", [0.4, 0.6]), ("published_malinois_component", True)]:
        with pytest.raises(ValueError, match="validation-qualified"):
            pair_from_blob(dict(metadata=good | {key: value}))


def test_hash_verified_before_deserialization(tmp_path):
    path = tmp_path / "bad.pt"
    path.write_text("not a checkpoint")
    with pytest.raises(ValueError, match="SHA256"):
        load_context_pair(path, "0"*64)
