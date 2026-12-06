import pytest
import torch

from minimol.models.construct_context import ConstructContextReg, InsertContextGate
from minimol.models.construct_reg_v2 import ConstructRegV2


def test_context_extension_is_exact_identity_and_stays_under_half_malinois():
    flanks = ['ACGT'*75,'TGCA'*75]
    base = ConstructRegV2(flanks=flanks).eval()
    model = ConstructContextReg(flanks).eval()
    model.load_base(base.state_dict())
    assert base.parameter_count<model.parameter_count<=2_053_591
    x = torch.nn.functional.one_hot(torch.randint(0,5,(2,200)),5).float().transpose(1,2)
    mask = torch.arange(200)[None]<torch.tensor([200,145])[:,None]
    with torch.no_grad():
        torch.testing.assert_close(model(x,mask),base(x,mask),atol=0,rtol=0)
    incomplete = dict(base.state_dict())
    incomplete.pop('project.1.weight')
    with pytest.raises(ValueError,match='shared weights'):
        model.load_base(incomplete)


def test_gate_learns_insert_context_and_ignores_noninsert_positions_in_insert_summary():
    gate = InsertContextGate(4,3)
    features = torch.randn(2,4,12,requires_grad=True)
    mask = torch.zeros(2,1,12)
    mask[:,:,4:8] = 1
    torch.testing.assert_close(gate(features,mask),features,atol=0,rtol=0)
    gate(features,mask).square().sum().backward()
    assert gate.expand.weight.grad.abs().sum()>0
    assert bool(torch.isfinite(features.grad).all())
    with torch.no_grad():
        gate.expand.weight.fill_(.1)
    actual = gate(features,mask)
    reversed_result = gate(features.flip(-1),mask.flip(-1)).flip(-1)
    torch.testing.assert_close(actual,reversed_result)
