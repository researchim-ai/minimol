import pytest
import torch

from minimol.models.construct_reg_v2 import ConstructRegV2

FLANKS = ['ACGT'*75,'TGCA'*75]


@pytest.mark.parametrize('recipe,low,high',[('construct_2m',0,2000000),('construct_4m',3500000,4000000)])
def test_parameter_caps_and_nonzero_finite_stem_gradient(recipe,low,high):
    torch.manual_seed(23)
    model = ConstructRegV2(recipe,FLANKS).train()
    assert low<model.parameter_count<=high
    x = torch.nn.functional.one_hot(torch.randint(0,5,(2,200)),5).permute(0,2,1).float()
    y = model(x)
    assert y.shape==(2,3) and torch.isfinite(y).all()
    y.square().mean().backward()
    assert torch.isfinite(model.stem[0].weight.grad).all()
    assert model.stem[0].weight.grad.abs().sum()>0
    assert model.encoder_receptive_field>=200


def test_actual_insert_flanks_padding_and_full_construct_rc_involution():
    model = ConstructRegV2(flanks=FLANKS).eval()
    x = torch.nn.functional.one_hot(torch.randint(0,5,(3,200)),5).permute(0,2,1).float()
    lengths = torch.tensor([200,199,17])
    mask = torch.arange(200)[None]<lengths[:,None]
    a = model.construct(x,mask)
    for i,n in enumerate(lengths.tolist()):
        start = (600-n)//2
        torch.testing.assert_close(a[i,:5,start:start+n],x[i,:,:n])
        torch.testing.assert_close(a[i,:5,:start],model.left[:,-start:])
        torch.testing.assert_close(a[i,:5,start+n:],model.right[:,:600-start-n])
        assert a[i,5].sum()==n
    assert torch.equal(model.reverse_construct(model.reverse_construct(a)),a)
    changed = x.clone().masked_fill(~mask[:,None],1234)
    assert torch.equal(model.construct(changed,mask),a)
    with torch.no_grad():
        full_batch = model(x,mask)
        single = torch.cat([model(x[i:i+1],mask[i:i+1]) for i in range(3)])
    torch.testing.assert_close(full_batch,single,atol=1e-6,rtol=1e-5)
    bad = mask.clone()
    bad[0,1]=False
    with pytest.raises(ValueError):
        model.construct(x,bad)
