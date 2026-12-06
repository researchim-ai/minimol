"""Synthetic mechanics fixtures; real biological results are separate artifacts."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from minimol.hub import core
from minimol.hub.panel_data import ASSAYS, MEMBER, TRIAGE_ASSAYS, merge_records, normalize
from minimol.hub.panel_env import PanelEnv, choose
from minimol.tracking import sha256_file


def test_merge_keeps_absence_distinct_from_zero_and_conflicts_unknown():
    blank=[None]*12
    first=blank.copy()
    first[0]=0
    second=blank.copy()
    second[1]=1
    conflict=blank.copy()
    conflict[0]=1
    base=dict(entity_id='e',group_id='g',smiles='CCO',source_record_id='sample')
    frame,audit=merge_records([base|dict(labels=labels) for labels in [first,second,conflict]])
    assert len(frame)==1 and np.isnan(frame.iloc[0][ASSAYS[0]])
    assert frame.iloc[0][ASSAYS[1]]==1 and np.isnan(frame.iloc[0][ASSAYS[2]])
    assert audit['conflicting_cells_by_assay']=={ASSAYS[0]:1}
    assert audit['duplicate_source_rows_merged']==2
    assert len(frame.iloc[0].source_record_ids)==3


def test_sdf_normalization_and_unexpected_archive_rejected(tmp_path):
    sdf=io.StringIO()
    writer=Chem.SDWriter(sdf)
    mol=Chem.MolFromSmiles('CCO')
    mol.SetProp('_Name','fixture')
    mol.SetProp('NR-AR','0')
    mol.SetProp('SR-p53','inconclusive')
    writer.write(mol)
    writer.flush()
    archive=tmp_path/'fixture.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr(MEMBER,sdf.getvalue())
    f,r=normalize(archive)
    assert len(f)==1 and f.iloc[0]['NR-AR']==0 and np.isnan(f.iloc[0]['SR-p53'])
    assert r['rejects']['unusable_nonbinary_assay_value']==1
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('../wrong.sdf',sdf.getvalue())
    with pytest.raises(ValueError,match='archive'):
        normalize(archive)


def test_unqueried_outcomes_never_change_public_state_or_strategy():
    p=[[.3,.4,.5],[.6,.7,.8]]
    a=PanelEnv(['a','b'],['x','y','z'],p,[[0,0,0],[0,0,0]],budget=3)
    b=PanelEnv(['a','b'],['x','y','z'],p,[[0,0,1],[1,1,1]],budget=3)
    oa,ob=a.reset(),b.reset()
    assert oa==ob and 'truth' not in oa and 'accuracy' not in oa
    for name in ['random','fixed_order','assay_uncertainty','profile_information','greedy_certification']:
        assert choose(oa,name,np.random.default_rng(11))==choose(ob,name,np.random.default_rng(11))
    action=dict(candidate_id='a',assay='x')
    assert a.step(action)==b.step(action)


def test_panel_cost_budget_certification_and_invalid_queries():
    env=PanelEnv(['a'],['x','y','z'],[[.2,.3,.4]],[[0,0,1]],budget=3)
    env.reset()
    obs=env.step(dict(candidate_id='a',assay='x'))
    assert obs['observed']=={'a':{'x':0}} and obs['remaining_budget']==2
    with pytest.raises(ValueError,match='invalid'):
        env.step(dict(candidate_id='a',assay='x'))
    assert env.observation()['spent']==1
    obs=env.step(dict(candidate_id='a',assay='z'))
    assert obs['certified']==[True] and obs['done'] and obs['queries']==2
    assert env._host_metrics()['certified_accuracy']==1
    with pytest.raises(RuntimeError,match='finished'):
        env.step(dict(candidate_id='a',assay='y'))
    with pytest.raises(ValueError,match='completely measured'):
        PanelEnv(['a'],['x','y'],[[.2,.4]],[[0,np.nan]])
    expensive=PanelEnv(['a'],['x','y'],[[.2,.4]],[[0,0]],costs=[2,2],budget=1)
    assert expensive.reset()['done']


def test_greedy_certification_prefers_last_unknown_assay():
    env=PanelEnv(['a','b'],['x','y'],[[.1,.1],[.7,.7]],[[0,0],[1,1]],budget=3)
    env.reset()
    obs=env.step(dict(candidate_id='a',assay='x'))
    assert choose(obs,'greedy_certification',np.random.default_rng(11))==dict(candidate_id='a',assay='y')


def test_failed_download_cleans_partial(tmp_path,monkeypatch):
    from minimol.hub import panel_data

    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    monkeypatch.setattr(panel_data.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(b'changed'))
    out=tmp_path/'data/raw/fetch'
    with pytest.raises(ValueError,match='changed'):
        panel_data.fetch(out)
    assert not (out/'download.part').exists() and not (out/'provenance.json').exists()


@pytest.fixture
def assembly(tmp_path,monkeypatch):
    from minimol.hub.core import digest, write_json

    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    root=tmp_path/'data/processed/panel'
    root.mkdir(parents=True)
    for split,indices in [('train',range(120)),('calibration',range(120,160)),('validation',range(160,240))]:
        rows=[]
        for i in indices:
            r=dict(entity_id=f'e{i}',group_id=f'g{i}',smiles='C'*(1+i%10)+'N'*(1+(i//10)%10)+'O'*(1+i//100))
            for j,a in enumerate(ASSAYS):
                r[a]=float((i+j)%3==0) if a in TRIAGE_ASSAYS or (i+j)%7 else np.nan
            rows.append(r)
        pd.DataFrame(rows).to_parquet(root/f'{split}.parquet',index=False)
    (root/'heldout.parquet').write_bytes(b'do not parse holdout')
    m=dict(schema='minimol_tox21_panel_v1',files={p.name:sha256_file(p) for p in root.iterdir()})
    m['identity']=digest(m)
    write_json(root/'manifest.json',m)
    original=pd.read_parquet

    def guarded(path,*args,**kwargs):
        assert 'heldout' not in str(path) and 'test.parquet' not in str(path)
        return original(path,*args,**kwargs)

    monkeypatch.setattr(pd,'read_parquet',guarded)
    return root,tmp_path


def test_fresh_masked_predictor_calibration_reload_and_panel_benchmark(assembly):
    from minimol.hub.core import read_json
    from minimol.hub.panel_benchmark import benchmark, evaluate, load_pools
    from minimol.hub.panel_model import predict, train

    root,workspace=assembly
    out=workspace/'artifacts/model'
    model=train(root,out,epochs=2,seconds=20)
    assert model['parameters']==297612 and model['pretrained_weights_used'] is False
    assert model['test_labels_read'] is False and len(model['metrics'])==12
    assert all(r['calibration_fitted'] for r in model['metrics'].values())
    p=predict(out,[dict(smiles='CCO')])[0]['probabilities']
    assert len(p)==12 and all(0<=v<=1 for v in p.values())
    run=workspace/'artifacts/benchmark'
    result=benchmark(root,out,run,budget=4)
    assert result['pools']==10 and result['evaluated_candidates']==80
    assert result['test_labels_read'] is False and result['surrogate_outcomes_used'] is False
    assert result['learned_acquisition_policy'] is False
    assert evaluate(run)['status']=='VERIFIED_FROZEN_PANEL_REPLAY'
    with pytest.raises(ValueError,match='before private'):
        load_pools(run/'validation_pools',mode='training')
    assert read_json(run/'validation_pools/public.json')[0]['split']=='validation'
    (out/'calibration.joblib').write_bytes(b'changed')
    with pytest.raises(ValueError,match='calibration changed'):
        predict(out,[dict(smiles='CCO')])


def test_panel_recipe_rejects_holdout_and_changed_preparation_flags(tmp_path):
    from minimol.hub.core import write_json
    from minimol.hub.panel_recipe import assemble, pin

    recipe=tmp_path/'recipe.json'
    write_json(recipe,dict(schema='minimol_recipe_v1',seed=11,include_test=False,
                           builder='minimol.hub.panel_data:v1',preprocessing=pin()))
    with pytest.raises(ValueError,match='does not materialize'):
        assemble(recipe,tmp_path/'out',include_test=True)
    with pytest.raises(ValueError,match='flags/code pin'):
        assemble(recipe,tmp_path/'out',seed=29)
