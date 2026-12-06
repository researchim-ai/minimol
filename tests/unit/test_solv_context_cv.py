import numpy as np
import pandas as pd
import pytest
import torch

from minimol.research_solv_context_cv import fit, sample_indices, score, split, summarize


def frame_and_folds():
    n=180
    frame=pd.DataFrame(dict(record_id=[str(i) for i in range(n)],family_id=[f'f{i//3}' for i in range(n)],
        solute_smiles=[f'molecule{i//3}' for i in range(n)],solvent_smiles=['O']*n,
        temperature_K=[298.]*n,publication_id=['paper']*n,solid_form_label=['form']*n,value=np.zeros(n)))
    folds=frame[['record_id','family_id']].copy()
    folds['fold']=np.arange(n)//3%3
    return frame,folds


def test_nested_split_has_no_family_overlap_and_is_id_aligned():
    frame,folds=frame_and_folds()
    parts=split(frame,folds.sample(frac=1,random_state=11),0)
    assert sum(map(len,parts.values()))==len(frame)
    for key in parts:
        for other in parts:
            if key!=other:
                assert not set(parts[key].family_id)&set(parts[other].family_id)
    bad=folds.copy()
    bad.loc[0,'fold']=1
    with pytest.raises(ValueError,match='grouped'):
        split(frame,bad,0)
    with pytest.raises(ValueError,match='coverage'):
        split(frame,folds.iloc[1:],0)


def test_equal_sample_budget_and_one_point_per_curve():
    curves=[np.arange(0,100),np.array([100]),np.array([101])]
    balanced=sample_indices(curves,102,'pair_curve',np.random.default_rng(11))
    uniform=sample_indices(curves,102,'pair_rows',np.random.default_rng(11))
    assert len(balanced)==len(uniform)==3
    assert 100 in balanced and 101 in balanced
    assert len(set(uniform))==3


def test_curve_macro_does_not_count_dense_curves_multiple_times():
    frame,_=frame_and_folds()
    frame=frame.iloc[:4].copy()
    values=np.array([0.,0.,0.,4.])
    result=score(frame,values)
    assert result['mae']==1.
    assert result['curve_macro_mae']==2.


def test_robustness_gate_rejects_bad_fold_and_requires_actual_gain():
    frame,folds=frame_and_folds()
    f=folds.fold.to_numpy()
    good=np.ones(len(frame))*.8
    unstable=good.copy()
    unstable[f==1]=1.1
    _,rows=summarize(frame,f,np.ones(len(frame)),dict(good=[good,good],unstable=[unstable,unstable]))
    assert rows['good']['robustness_gate']
    assert not rows['unstable']['robustness_gate']


def test_evaluation_labels_never_select_checkpoint():
    torch.set_num_threads(1)
    n=6
    frame=pd.DataFrame(dict(solute_smiles=['CC']*n,solvent_smiles=['O']*n,
        publication_id=[str(i) for i in range(n)],solid_form_label=['form']*n,
        family_id=[str(i) for i in range(n)],value=np.linspace(-2.,-1.,n)))
    parts={name:frame.copy() for name in ['train','calibration','evaluation']}
    molecules=np.random.default_rng(11).random((2,1032),dtype=np.float32)
    inputs={role:dict(solute=np.zeros(n,dtype=np.int64),solvent=np.ones(n,dtype=np.int64),temperature=np.zeros((n,2),np.float32)) for role in parts}
    state=dict(target_mean=-1.5,target_scale=1.)
    budget=dict(epochs=2,batch=1024,fit_seconds=30)
    row,a,pred=fit('pair_curve',11,parts,molecules,inputs,state,'cpu',budget)
    parts['evaluation']=parts['evaluation'].assign(value=99999.)
    other,b,again=fit('pair_curve',11,parts,molecules,inputs,state,'cpu',budget)
    assert row['best_epoch']==other['best_epoch']
    for key in a:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    np.testing.assert_array_equal(pred,again)


def test_two_seed_bundle_averages_logs_and_detects_tampering(tmp_path):
    import json

    from minimol.research_solv_context_cv import Model
    from minimol.solv_context_cv_inference import predict
    from minimol.tracking import sha256_file
    torch.set_num_threads(1)
    state=dict(descriptor_mean=[0.]*8,descriptor_scale=[1.]*8,target_mean=0.,target_scale=1.)
    (tmp_path/'normalization.json').write_text(json.dumps(state))
    for seed,offset in [(11,-2.),(29,-4.)]:
        model=Model('pair_curve')
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.head[-1].bias[0]=offset
        torch.save(model.state_dict(),tmp_path/f'seed{seed}.pt')
    m=dict(schema='minimol_solv_context_cv_bundle_v1',seeds=[11,29],recipe='pair_curve',code_pins={},
        files={p.name:sha256_file(p) for p in tmp_path.iterdir()})
    (tmp_path/'manifest.json').write_text(json.dumps(m))
    rows=[dict(solute_smiles='CCO',solvent_smiles='O',temperature_K=300.)]
    result=predict(tmp_path,rows)
    assert result[0]['log10_mole_fraction']==pytest.approx(-3.)
    assert result[0]['mole_fraction']==pytest.approx(.001)
    assert predict(tmp_path,rows,True)[0]['log10_mole_fraction']==pytest.approx(-2.)
    (tmp_path/'normalization.json').write_text('{}')
    with pytest.raises(ValueError,match='bundle changed'):
        predict(tmp_path,rows)
