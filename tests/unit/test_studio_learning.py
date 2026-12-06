"""Mechanics fixtures, not biological evidence."""
import numpy as np
import pandas as pd
import pytest
import torch

from minimol.hub import core
from minimol.hub.acquisition import (
    Actor,
    episode,
    evaluate_bundle,
    representatives,
    state_features,
    task_from_rows,
)
from minimol.hub.core import digest, read_json, write_json
from minimol.hub.multitask import masked_loss, metrics, predict, train
from minimol.hub.studio_data import development, global_firewall
from minimol.tracking import sha256_file


def test_cross_endpoint_firewall_preserves_evaluation_and_removes_other_task_leak():
    frame = pd.DataFrame([dict(source_id=s,entity_id=e,group_id=g,split=p,value=v)
                          for s,e,g,p,v in [('a','same','one','train',1),('b','same','one','validation',2),
                                            ('a','other','shared','train',3),('b','third','shared','test',4),
                                            ('a','clean','unique','train',5)]])
    kept,q = global_firewall(frame)
    assert q.entity_id.tolist()==['same','other']
    assert kept[kept.split=='train'].entity_id.tolist()==['clean']
    pd.testing.assert_frame_equal(kept[kept.split!='train'],frame[frame.split!='train'])


def test_missing_targets_have_no_loss_or_gradient_and_heads_keep_units():
    logits = torch.tensor([[.2,3.],[.3,4.],[.1,5.]],requires_grad=True)
    targets = torch.tensor([[1.,float('nan')],[0.,2.],[float('nan'),1.]])
    mask = torch.tensor([[True,False],[True,True],[False,True]])
    loss = masked_loss(logits,targets,mask,['binary','regression'])
    altered = targets.clone()
    altered[~mask]=1e20
    assert torch.equal(loss,masked_loss(logits,altered,mask,['binary','regression']))
    loss.backward()
    assert (logits.grad[~mask]==0).all() and torch.isfinite(logits.grad).all()


def test_constant_regression_baseline_serializes_without_nan():
    constant = np.full(983,-2.926125123456)
    result = metrics(np.arange(983,dtype=float),constant,'regression')
    assert result['spearman'] is None
    import json
    json.dumps(result,allow_nan=False)


def test_pool_sampling_is_label_blind_and_scaffold_disjoint():
    frame = pd.DataFrame([dict(entity_id=f'e{i}',group_id=f'g{i//2}',value=i) for i in range(100)])
    a = representatives(frame,11)
    b = representatives(frame.assign(value=frame.value[::-1].to_numpy()),11)
    assert a.entity_id.tolist()==b.entity_id.tolist()
    assert not a.group_id.duplicated().any()
    assert not set(a.iloc[:16].group_id)&set(a.iloc[16:32].group_id)


def test_acquisition_uses_only_queried_outcomes_and_exact_budget():
    from minimol.environments.selection import SelectionEnv

    rows = pd.DataFrame([dict(entity_id=f'e{i}',smiles='C'*(i+1),value=float(i)) for i in range(16)])
    source = dict(id='fixture',assay_id='fixture',endpoint='fixture',units='fixture',decision='LOCAL_USE')
    task,values = task_from_rows(rows,source,'fixture','train',0.,0)
    xmap = {f'e{i}':np.eye(16,dtype=np.float32)[i] for i in range(16)}
    pmap = {f'e{i}':float(i)/10 for i in range(16)}
    a = SelectionEnv(task,values)
    b = SelectionEnv(task,values|{'e15':999.})
    oa,_ = a.reset(11)
    ob,_ = b.reset(11)
    assert oa==ob
    oa,*_ = a.step(dict(type='query',candidate_id='e0'))
    ob,*_ = b.step(dict(type='query',candidate_id='e0'))
    assert torch.equal(state_features(oa,xmap,pmap,0.,1.)[1],state_features(ob,xmap,pmap,0.,1.)[1])
    result,_,trace = episode(task,values,'learned',xmap,pmap,0.,1.,seed=11,actor=Actor(),training=True)
    assert result['queries']==4 and len(set(result['query_ids']))==4 and len(trace)==4
    assert result['selected_value']==max(values[k] for k in result['query_ids'])


@pytest.fixture
def studio_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    root = tmp_path/'data/processed/studio'
    root.mkdir(parents=True)
    sources = [dict(id='tdc.ames',kind='binary',task_index=0,units='fixture_binary',assay_id='ames',endpoint='ames',decision='LOCAL_USE'),
               dict(id='tdc.solubility_aqsoldb',kind='regression',task_index=1,units='fixture_units',assay_id='solubility',endpoint='solubility',decision='LOCAL_USE')]
    for split,indices in [('train',range(160)),('validation',range(160,240))]:
        rows=[]
        for i in indices:
            smiles='C'*(1+i%10)+'N'*(1+(i//10)%10)+'O'*(1+i//100)
            for j in range(2):
                rows.append(dict(record_id=f'r{j}-{i}',entity_id=f'e{i}',group_id=f'g{i}',smiles=smiles,
                                 task_index=j,assay_id=sources[j]['assay_id'],value=float(i%10>=5) if j==0 else i%10+(i//10)/10))
        pd.DataFrame(rows).to_parquet(root/f'{split}.parquet',index=False)
    (root/'test.parquet').write_bytes(b'sealed invalid table; do not parse')
    m = dict(schema='minimol_studio_assembly_v1',sources=sources,files={p.name:sha256_file(p) for p in root.iterdir()})
    m['identity']=digest(m)
    write_json(root/'manifest.json',m)
    original=pd.read_parquet

    def guard(path,*a,**kw):
        assert not str(path).endswith('test.parquet')
        return original(path,*a,**kw)

    monkeypatch.setattr(pd,'read_parquet',guard)
    return root,tmp_path


def test_joint_fit_controls_train_only_scaling_and_runtime_integrity(studio_fixture):
    root,workspace = studio_fixture
    out=workspace/'artifacts/joint'
    result=train(root,out,epochs=2,seconds_per_fit=20)
    t,v,_=development(root)
    assert result['test_labels_read'] is False and len(result['tasks'])==2
    assert result['stats'][1]['mean']==pytest.approx(t[t.task_index==1].value.mean())
    assert result['stats'][1]['mean']!=pytest.approx(v[v.task_index==1].value.mean())
    assert len(result['training']['history'])==2
    assert (out/'single_0.pt').exists() and (out/'linear_1.joblib').exists()
    p=predict(out,[dict(smiles='CCO',source_id='tdc.ames'),dict(smiles='CCO',source_id='tdc.solubility_aqsoldb')])
    assert 0<p[0]['prediction']<1 and p[1]['units']=='fixture_units'
    with pytest.raises(ValueError,match='endpoint'):
        predict(out,[dict(smiles='CCO',source_id='unknown')])
    (out/'model.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='changed'):
        predict(out,[dict(smiles='CCO',source_id='tdc.ames')])


def test_train_policy_frozen_reload_evaluation_and_split_gate(studio_fixture):
    from minimol.environments.bundles import load_bundle
    from minimol.hub.acquisition import train as train_policy

    root,workspace=studio_fixture
    predictor=workspace/'artifacts/predictor'
    train(root,predictor,epochs=1,seconds_per_fit=20)
    original_sha=sha256_file(predictor/'model.pt')
    policy=workspace/'artifacts/policy'
    result=train_policy(root,predictor,policy,episodes=8,seconds=30)
    assert result['training_episodes']==8 and result['validation_fit'] is False
    assert result['validation_pools']==5 and result['test_labels_read'] is False
    assert original_sha==sha256_file(predictor/'model.pt')
    assert len(read_json(policy/'training.json')['history'])==8
    replay=evaluate_bundle(policy,predictor,policy/'validation_pools')
    assert np.mean([r['selected_value'] for r in replay])==pytest.approx(result['metrics']['learned']['mean_selected'])
    with pytest.raises(ValueError,match='rejects evaluation'):
        load_bundle(policy/'validation_pools',mode='training')
    assert all(r['queries']==4 for r in replay)
    (policy/'policy.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='changed'):
        evaluate_bundle(policy,predictor,policy/'validation_pools')


def test_portable_recipe_rejects_payload_code_and_metadata_drift(tmp_path,monkeypatch):
    from minimol.hub import studio_recipe
    from minimol.hub.core import Source

    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    entries={}
    payloads={}
    for name in ['first','second']:
        file=tmp_path/f'data/raw/{name}.parquet'
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(b'fixture bytes, no biological evidence')
        s=Source(id='tdc.'+name,domain='molecule',title='fixture',url='https://example.org',citation='fixture',
                 version='v1',license='fixture',license_evidence='unit test',decision='LOCAL_USE',adapter='tdc',
                 local_path=str(file.relative_to(tmp_path)),endpoint=name)
        entries[s.id]=s
        payloads[s.id]=dict(path=s.local_path,sha256=sha256_file(file))
    monkeypatch.setattr(studio_recipe,'catalog',lambda:entries)
    codes={}
    for name in studio_recipe.CODE_PATHS:
        p=tmp_path/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text('fixture source bytes')
        codes[name]=sha256_file(p)
    recipe=dict(schema='minimol_studio_recipe_v1',sources=[s.model_dump() for s in entries.values()],
                payloads=payloads,code_hashes=codes,seed=11,test_materialized=False)
    recipe['identity']=digest(recipe)
    path=tmp_path/'recipe.json'
    write_json(path,recipe)
    assert studio_recipe.check_recipe(path)[1]==list(entries)
    payload=tmp_path/payloads['tdc.first']['path']
    original=payload.read_bytes()
    payload.write_bytes(b'changed')
    with pytest.raises(ValueError,match='payload changed'):
        studio_recipe.check_recipe(path)
    payload.write_bytes(original)
    (tmp_path/studio_recipe.CODE_PATHS[0]).write_text('changed source')
    with pytest.raises(ValueError,match='preparation code changed'):
        studio_recipe.check_recipe(path)
