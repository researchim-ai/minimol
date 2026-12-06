import numpy as np
import pandas as pd
import pytest
import torch

from minimol.research_solv_context import ContextNet, control_features, representation


@pytest.mark.parametrize("family",["concat","pair_inverse_t"])
def test_context_models_are_bounded_and_batch_equivariant(family):
    torch.manual_seed(11)
    model=ContextNet(family,128).eval()
    a,b,t=torch.rand(3,1032),torch.rand(3,1032),torch.rand(3,2)
    with torch.no_grad():
        x=model(a,b,t)
        y=model(a.flip(0),b.flip(0),t.flip(0))
    torch.testing.assert_close(x,y.flip(0),atol=1e-5,rtol=1e-5)
    assert sum(p.numel() for p in model.parameters())<1_500_000


def test_pair_model_coefficients_do_not_depend_on_temperature():
    model=ContextNet('pair_inverse_t',128).eval()
    a=torch.rand(1,1032).repeat(3,1)
    b=torch.rand(1,1032).repeat(3,1)
    t=torch.tensor([[0.,-1.],[0.,0.],[0.,1.]])
    with torch.no_grad():
        values=model(a,b,t)
    assert values[1].item()==pytest.approx(((values[0]+values[2])/2).item(),abs=1e-5)


def test_normalization_and_feature_pool_do_not_use_validation_targets():
    train=pd.DataFrame(dict(solute_smiles=['CCO','CCN'],solvent_smiles=['O','CCO'],temperature_K=[298.,320.],value=[-2.,-3.]))
    val=pd.DataFrame(dict(solute_smiles=['c1ccccc1'],solvent_smiles=['O'],temperature_K=[300.],value=[-1.]))
    a,inputs,state=representation(dict(train=train,validation=val))
    b,other,state2=representation(dict(train=train,validation=val.assign(value=99999.)))
    np.testing.assert_array_equal(a,b)
    assert state==state2
    assert control_features(a,inputs['validation']).shape==(1,2066)
    assert control_features(a,other['validation'],True).shape==(1,34)
