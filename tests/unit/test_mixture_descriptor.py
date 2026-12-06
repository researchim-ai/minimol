import numpy as np
import pandas as pd
import torch

from minimol.research_mixture_descriptor import DescriptorNet, fit, normalize, normalized_linear


def test_residual_starts_as_frozen_ridge_and_counts_fitted_coefficients():
    torch.set_num_threads(1)
    rng=np.random.default_rng(11)
    raw=rng.normal(size=(8,35)).astype(np.float32)
    state=dict(feature_mean=rng.normal(size=35).tolist(),feature_scale=rng.uniform(.5,2,size=35).tolist())
    ridge=dict(coef=rng.normal(size=35).tolist(),intercept=.7)
    c,b=normalized_linear(ridge,state)
    model=DescriptorNet('descriptor_ridge_residual',c,b).eval()
    x=((raw-np.array(state['feature_mean']))/np.array(state['feature_scale'])).astype(np.float32)
    with torch.no_grad():
        result=model(torch.from_numpy(x)).numpy()
    expected=raw@np.array(ridge['coef'])+ridge['intercept']
    np.testing.assert_allclose(result,expected,rtol=1e-5,atol=2e-6)
    assert sum(p.numel() for p in model.parameters())==6785
    assert not model.linear_coef.requires_grad
    assert len(model.linear_coef)==35
    model=DescriptorNet('descriptor_mlp',c,b).eval()
    with torch.no_grad():
        assert torch.all(model(torch.from_numpy(x))==0.)


def test_feature_normalization_is_fit_only_and_unclipped():
    train=np.arange(70,dtype=np.float32).reshape(2,35)
    evaluation=np.ones((1,35),np.float32)*10000
    a,state=normalize(dict(train=train,evaluation=evaluation),{})
    b,other=normalize(dict(train=train,evaluation=evaluation*2),{})
    assert state==other
    np.testing.assert_array_equal(a['train'],b['train'])
    assert a['evaluation'].max()>10


def test_evaluation_targets_cannot_change_descriptor_weights():
    torch.set_num_threads(1)
    rng=np.random.default_rng(11)
    f=pd.DataFrame(dict(solute_smiles=['CCN']*6,solvent_a_smiles=['CCO']*6,solvent_b_smiles=['O']*6,
        publication_id=[str(i) for i in range(6)],family_id=[str(i) for i in range(6)],value=np.linspace(-2.,-1.,6)))
    parts={name:f.copy() for name in ['train','calibration','evaluation']}
    matrices={name:rng.normal(size=(6,35)).astype(np.float32) for name in parts}
    state=dict(feature_mean=[0.]*35,feature_scale=[1.]*35,target_mean=-1.5,target_scale=1.)
    ridge=dict(coef=[.01]*35,intercept=0.)
    budget=dict(epochs=2,batch=4,fit_seconds=30)
    row,a,pred=fit('descriptor_ridge_residual',11,parts,matrices,state,ridge,'cpu',budget)
    parts['evaluation']=parts['evaluation'].assign(value=99999.)
    other,b,again=fit('descriptor_ridge_residual',11,parts,matrices,state,ridge,'cpu',budget)
    assert row['best_epoch']==other['best_epoch']
    assert row['row_coverage_at_checkpoint']==1.
    assert row['total_fitted_parameters']==6821
    for key in a:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    np.testing.assert_array_equal(pred,again)


def test_descriptor_only_native_features_match_training_without_fingerprints(monkeypatch):
    from rdkit.Chem import rdFingerprintGenerator

    from minimol.mixture_descriptor_inference import encode
    from minimol.research_mixture_baseline import representation
    frame=pd.DataFrame(dict(solute_smiles=['CCN','CCO'],solvent_a_smiles=['CCO']*2,solvent_b_smiles=['O']*2,
        solvent_a_mole_fraction=[.25,.75],temperature_K=[298.,310.],value=[-2.,-3.]))
    raw,state=representation({'train':frame})
    matrices,state=normalize(raw,state)
    def forbidden(*args,**kwargs):
        raise AssertionError('fingerprints must not be constructed by descriptor inference')
    monkeypatch.setattr(rdFingerprintGenerator,'GetMorganGenerator',forbidden)
    query=[dict(solute_smiles=r.solute_smiles,solvent1_smiles=r.solvent_a_smiles,solvent2_smiles=r.solvent_b_smiles,
        fraction1=r.solvent_a_mole_fraction,fraction2=1-r.solvent_a_mole_fraction,fraction_type='mole',temperature_K=r.temperature_K) for r in frame.itertuples()]
    actual=encode(query,state).numpy()
    np.testing.assert_allclose(actual,matrices['train'],atol=1e-6,rtol=1e-6)
    swapped=[r|dict(solvent1_smiles=r['solvent2_smiles'],solvent2_smiles=r['solvent1_smiles'],fraction1=r['fraction2'],fraction2=r['fraction1']) for r in query]
    np.testing.assert_array_equal(actual,encode(swapped,state).numpy())
