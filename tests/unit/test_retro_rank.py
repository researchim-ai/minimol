import torch

from minimol.models.retro_rank import RetroRank


def test_ranker_is_compact_permutation_equivariant_and_hard_masks_invalid_options():
    torch.manual_seed(3)
    model = RetroRank().eval()
    assert model.parameter_count<=2_053_591
    product = torch.randn(2,2048)
    options = torch.randn(2,4,2048)
    context = torch.randn(2,16)
    features = torch.randn(2,4,16)
    valid = torch.tensor([[True,False,True,True],[False,False,False,False]])
    result = model.choose(product,options,context,features,valid)
    assert result['option_index'][1]==-1 and result['abstain'][1]
    assert result['choice_probability'][0,1]==0
    assert result['choice_probability'][1].sum()==0
    assert result['choice_probability'][0].sum().item()==1.
    order = torch.tensor([3,1,0,2])
    permuted = model.choose(product,options[:,order],context,features[:,order],valid[:,order])
    torch.testing.assert_close(permuted['choice_probability'],result['choice_probability'][:,order])


def test_ranker_learns_from_valid_choice_without_changing_option_count_contract():
    model = RetroRank(fp_size=32,context_size=2,option_size=3).train()
    logits = model(torch.rand(2,32),torch.rand(2,5,32),torch.rand(2,2),torch.rand(2,5,3),
                   torch.ones(2,5,dtype=torch.bool))
    loss = torch.nn.functional.cross_entropy(logits,torch.tensor([0,4]))
    loss.backward()
    assert bool(torch.isfinite(loss))
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
