import numpy as np
import pandas as pd
import pytest
import torch

from minimol.research_mixture_cv import fit, sample, summarize
from minimol.research_mixture_folds import assign
from minimol.research_solv_context_cv import split


def frame():
    n=180
    return pd.DataFrame(dict(record_id=[str(i) for i in range(n)],family_id=[f'f{i//3}' for i in range(n)],
        solute_smiles=[f'mol{i//3}' for i in range(n)],solvent_a_smiles=['CCO']*n,solvent_b_smiles=['O']*n,
        solvent_a_mole_fraction=[.25]*n,temperature_K=[298.]*n,publication_id=['paper']*n,value=np.zeros(n)))


def test_folds_are_family_grouped_order_independent_and_outcome_blind():
    f=frame()
    a=assign(f)
    changed=f.sample(frac=1,random_state=11).assign(value=99999.)
    b=assign(changed)
    assert a.set_index('record_id').fold.to_dict()==b.set_index('record_id').fold.to_dict()
    assert a.groupby('family_id').fold.nunique().max()==1
    assert a.groupby('fold').size().max()-a.groupby('fold').size().min()<=3
    for fold in range(3):
        parts=split(f,a,fold)
        for name in parts:
            for other in parts:
                if name!=other:
                    assert not set(parts[name].family_id)&set(parts[other].family_id)


def test_family_sampler_balances_families_under_equal_sample_budget():
    curves=[np.array([i]) for i in range(10)]
    groups=[list(range(9)),[9]]
    rng=np.random.default_rng(11)
    draws=np.concatenate([sample(curves,groups,10,'family_uniform',rng) for _ in range(1000)])
    assert .45<(draws==9).mean()<.55
    for name in ['curve_uniform','row_uniform','family_uniform']:
        assert len(sample(curves,groups,10,name,rng))==10
    assert len(set(sample(curves,groups,10,'curve_uniform',rng)))==10


def test_robustness_gate_rejects_bad_fold_and_single_seed_dependence():
    f=frame()
    ids=assign(f).fold.to_numpy()
    good=np.ones(len(f))*.8
    unstable=good.copy()
    unstable[ids==1]=1.1
    _,r=summarize(f,ids,np.ones(len(f)),dict(good=[good,good],unstable=[unstable,unstable],seed_sensitive=[good*.1,good*1.5]))
    assert r['good']['robustness_gate']
    assert not r['unstable']['robustness_gate']
    assert not r['seed_sensitive']['robustness_gate']


def test_checkpoint_selection_ignores_evaluation_labels():
    torch.set_num_threads(1)
    n=6
    f=pd.DataFrame(dict(solute_smiles=['CCN']*n,solvent_a_smiles=['CCO']*n,solvent_b_smiles=['O']*n,
        publication_id=[str(i) for i in range(n)],family_id=[str(i) for i in range(n)],value=np.linspace(-2.,-1.,n)))
    parts={name:f.copy() for name in ['train','calibration','evaluation']}
    molecules=np.random.default_rng(11).random((3,1032),dtype=np.float32)
    inputs={role:dict(solute_smiles=np.zeros(n,dtype=np.int64),solvent_a_smiles=np.ones(n,dtype=np.int64),
        solvent_b_smiles=np.full(n,2,dtype=np.int64),fraction=np.ones(n,np.float32)*.5,temperature=np.zeros((n,2),np.float32)) for role in parts}
    state=dict(target_mean=-1.5,target_scale=1.)
    budget=dict(epochs=2,batch=1024,fit_seconds=30)
    row,a,pred=fit('curve_uniform',11,parts,molecules,inputs,state,'cpu',budget)
    parts['evaluation']=parts['evaluation'].assign(value=99999.)
    other,b,again=fit('curve_uniform',11,parts,molecules,inputs,state,'cpu',budget)
    assert row['best_epoch']==other['best_epoch']
    for key in a:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    np.testing.assert_array_equal(pred,again)


def test_oof_summary_rejects_incomplete_coverage():
    f=frame()
    with pytest.raises(ValueError,match='finite aligned'):
        summarize(f,assign(f).fold.to_numpy(),np.full(len(f),np.nan),{})


def test_coverage_replay_depends_on_sampling_not_targets():
    from minimol.research_mixture_cv_diagnostics import exposure
    f=frame()
    row=exposure(f,'curve_uniform',11,5)
    changed=exposure(f.assign(value=99999.),'curve_uniform',11,5)
    assert row==changed
    assert row['total_sample_draws']==60*5
    assert row['curves_observed']==60
    assert 60<=row['distinct_rows']<=180
    assert row['distinct_rows']+row['unseen_fit_rows']==len(f)


def test_support_distinguishes_unseen_pair_from_extrapolation():
    from minimol.research_mixture_cv_diagnostics import support
    train=pd.DataFrame(dict(solvent_a_smiles=['CCO','CCO'],solvent_b_smiles=['O','O'],
        solvent_a_mole_fraction=[.25,.75],temperature_K=[298.,320.]))
    evaluation=pd.DataFrame(dict(solvent_a_smiles=['CCO','CCO','CCN'],solvent_b_smiles=['O']*3,
        solvent_a_mole_fraction=[.5,.9,.5],temperature_K=[300.,290.,300.],publication_id=['new']*3,input_fraction_type=['mole']*3))
    r=support(train.assign(publication_id='old'),evaluation)
    assert r.composition_support.tolist()==['within_fit_range','outside_fit_range','unseen_pair']
    assert r.temperature_support.tolist()==['within_fit_range','outside_fit_range','unseen_pair']
    assert r.publication.tolist()==['new_publication']*3


def test_fullpass_weights_preserve_equal_system_objective():
    from minimol.research_mixture_fullpass import weights
    f=pd.DataFrame(dict(solute_smiles=['a']*9+['b'],solvent_a_smiles=['CCO']*10,solvent_b_smiles=['O']*10,publication_id=['paper']*10))
    w=weights(f)
    errors=np.array([1.]*9+[9.])
    assert w.mean()==pytest.approx(1.)
    assert np.mean(w*errors)==pytest.approx((1.+9.)/2)
    assert np.mean(w[:9])*9==pytest.approx(w[9])


def test_fullpass_checkpoints_require_a_complete_row_pass():
    from minimol.research_mixture_fullpass import fit
    torch.set_num_threads(1)
    n=6
    f=pd.DataFrame(dict(solute_smiles=['CCN']*n,solvent_a_smiles=['CCO']*n,solvent_b_smiles=['O']*n,
        publication_id=[str(i) for i in range(n)],family_id=[str(i) for i in range(n)],value=np.linspace(-2.,-1.,n)))
    parts={name:f.copy() for name in ['train','calibration','evaluation']}
    molecules=np.random.default_rng(11).random((3,1032),dtype=np.float32)
    inputs={role:dict(solute_smiles=np.zeros(n,dtype=np.int64),solvent_a_smiles=np.ones(n,dtype=np.int64),
        solvent_b_smiles=np.full(n,2,dtype=np.int64),fraction=np.ones(n,np.float32)*.5,temperature=np.zeros((n,2),np.float32)) for role in parts}
    state=dict(target_mean=-1.5,target_scale=1.)
    row,a,pred=fit(11,parts,molecules,inputs,state,'cpu',dict(epochs=2,batch=4,fit_seconds=30))
    assert row['samples_per_epoch']==n
    assert row['optimizer_steps']==4
    assert row['row_coverage_at_checkpoint']==1.
    parts['evaluation']=parts['evaluation'].assign(value=99999.)
    _,b,again=fit(11,parts,molecules,inputs,state,'cpu',dict(epochs=2,batch=4,fit_seconds=30))
    for key in a:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    np.testing.assert_array_equal(pred,again)
