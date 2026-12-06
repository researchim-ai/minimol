import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from test_panel_studio import assembly as assembly

from minimol.hub.panel_calibration_v2 import apply, fit_wrapper, predict, select
from minimol.hub.panel_model import train
from minimol.tracking import sha256_file


def test_group_crossfit_corrects_known_overconfidence_without_splitting_scaffolds():
    rng=np.random.default_rng(42)
    z=rng.normal(0,5,600)
    y=rng.binomial(1,expit(z/3.5)).astype(float)
    groups=np.repeat(np.arange(100),6)
    params,reports,folds=select(z[:,None],y[:,None],groups)
    assert reports[0]['selected'] in {'temperature','platt'}
    assert reports[0]['candidate_oof_brier'][reports[0]['selected']]<reports[0]['candidate_oof_brier']['identity']
    assert np.mean((apply(z[:,None],params)[:,0]-y)**2)<np.mean((expit(z)-y)**2)
    frame=pd.DataFrame(folds)
    frame['group']=[groups[i] for i in frame.calibration_row]
    assert frame.groupby('group').fold.nunique().max()==1
    p2,r2,f2=select(z[:,None],y[:,None],groups)
    assert params==p2 and reports==r2 and folds==f2


def test_calibration_selector_keeps_identity_with_rare_class_or_missing_labels():
    z=np.zeros((100,2))
    y=np.column_stack([np.r_[np.ones(99),0],np.full(100,np.nan)])
    p,r,_=select(z,y,np.repeat(np.arange(20),5))
    assert all(v['method']=='identity' for v in p)
    assert all(v['reason']=='insufficient_calibration_support' for v in r)
    with pytest.raises(ValueError,match='binary'):
        select(np.zeros((100,1)),np.full((100,1),2.),np.arange(100))


def test_selection_sealed_before_validation_and_frozen_predictor_unchanged(assembly,monkeypatch):
    root,workspace=assembly
    base=workspace/'artifacts/base'
    train(root,base,epochs=2,seconds=20)
    base_sha=sha256_file(base/'model.pt')
    out=workspace/'artifacts/calibration'
    original=pd.read_parquet

    def guarded(path,*args,**kwargs):
        if str(path).endswith('validation.parquet'):
            assert (out/'selection.json').is_file(), 'validation labels accessed before calibration decision sealed'
        return original(path,*args,**kwargs)

    monkeypatch.setattr(pd,'read_parquet',guarded)
    report=fit_wrapper(root,[base],out)
    assert report['model_count']==1 and report['parameters_total']==297612
    assert report['validation_labels_read_for_calibration_selection'] is False
    assert report['base_checkpoint_selection_used_validation'] is True
    assert base_sha==sha256_file(base/'model.pt')
    assert report['macro']['raw']['brier']==pytest.approx(report['macro']['selected']['brier'])
    result=predict(out,[dict(smiles='CCO')])
    assert len(result[0]['probabilities'])==12
    assert all(0<=v<=1 for v in result[0]['probabilities'].values())
    (out/'selection.json').write_text('{}')
    with pytest.raises(ValueError,match='files changed'):
        predict(out,[dict(smiles='CCO')])


def test_raw_ensemble_is_exact_mean_and_counts_three_networks(assembly):
    import torch

    from minimol.hub.panel_model import features
    from minimol.hub.panel_model import runtime as base_runtime
    from minimol.hub.panel_raw_ensemble import export, probabilities

    root,workspace=assembly
    bases=[]
    for seed in [11,29,47]:
        path=workspace/f'artifacts/base{seed}'
        train(root,path,seed=seed,epochs=1,seconds=20)
        bases.append(path)
    wrapper=workspace/'artifacts/ensemble_calibration'
    fit_wrapper(root,bases,wrapper)
    raw=workspace/'artifacts/raw_ensemble'
    report=export(wrapper,raw)
    frame=pd.DataFrame([dict(smiles='CCO')])
    outputs,_=probabilities(raw,frame)
    x=torch.tensor(features(frame))
    expected=[]
    for path in bases:
        model,_,_=base_runtime(path)
        with torch.no_grad():
            expected.append(model(x).sigmoid().numpy())
    assert np.allclose(outputs,np.mean(expected,axis=0),atol=1e-7)
    assert report['model_count']==3 and report['parameters_total']==892836
    assert report['calibration_parameters']==0
    (wrapper/'report.json').write_text('{}')
    with pytest.raises(ValueError,match='parent metadata changed'):
        probabilities(raw,frame)
