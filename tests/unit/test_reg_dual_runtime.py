import json

import pytest
import torch
from torch import nn

from minimol.reg_dual_runtime import DualReg, load_dual


def test_same_mask_fixed_arithmetic_and_component_parameter_accounting():
    mask = torch.ones(2, 10, dtype=torch.bool)

    class Point(nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = nn.Parameter(torch.tensor(float(offset)))

        def forward(self, x, pad_mask):
            assert pad_mask is mask
            return x + self.offset

    model = DualReg(Point(2), Point(4)).eval()
    out = model(torch.zeros(2, 3), mask)
    torch.testing.assert_close(out, torch.full((2, 3), 3.0))
    assert model.parameter_count == 2


def test_invalid_manifest_and_device_rejected_before_checkpoint_load(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(dict(schema="minimol_reg_dual_teacher_v1", blend=[0.3, 0.7])))
    with pytest.raises(ValueError, match="SHA256"):
        load_dual(path, "0" * 64)
    with pytest.raises(ValueError, match="fixed arithmetic"):
        load_dual(path)
    with pytest.raises(ValueError, match="GPU0"):
        load_dual(path, device="cuda:1")
