import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from minimol.research_mixture_audit import COLUMNS, composition
from minimol.research_mixture_baseline import representation
from minimol.research_mixture_data import role, select_targets


def test_mass_to_mole_conversion_and_component_swap():
    a,b,x,pure=composition('CCO','O',.5,.5,'mass')
    ma,mb=[Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in [a,b]]
    assert x==pytest.approx((.5/ma)/(.5/ma+.5/mb))
    assert not pure
    assert composition('O','CCO',.5,.5,'mass')[:3]==pytest.approx((a,b,x))


def test_mole_composition_and_pure_boundary():
    a,b,x,pure=composition('CCO','O',.25,.75,'mole')
    other=composition('O','CCO',.75,.25,'mole')
    assert (a,b)==other[:2]
    assert x==pytest.approx(other[2])
    assert not pure
    assert composition('CCO','O',1.,0.,'mole')[-1]


@pytest.mark.parametrize('fractions,basis', [((.2,.3),'mole'),((float('nan'),1.),'mass'),((-.1,1.1),'mole'),((.5,.5),'volume')])
def test_invalid_composition_is_rejected(fractions,basis):
    with pytest.raises(ValueError):
        composition('CCO','O',*fractions,basis)


def test_symmetry_and_train_only_scaling_ignore_validation_targets():
    train=pd.DataFrame(dict(solute_smiles=['CCN','CCO'],solvent_a_smiles=['CCO','CCO'],solvent_b_smiles=['O','O'],solvent_a_mole_fraction=[.25,.75],temperature_K=[298.,310.],value=[-2.,-3.]))
    validation=train.iloc[:1].copy().assign(solute_smiles='c1ccccc1')
    original,state=representation(dict(train=train,validation=validation))
    changed=validation.assign(value=99999.,solvent_a_smiles='O',solvent_b_smiles='CCO',solvent_a_mole_fraction=.75)
    other,state2=representation(dict(train=train,validation=changed))
    assert state==state2
    np.testing.assert_allclose(original['validation'],other['validation'],rtol=1e-6,atol=1e-6)
    assert original['train'].shape==(2,35)


def test_target_qc_never_changes_family_role_of_survivors():
    frame=pd.DataFrame(dict(record_id=['a','b','c'],family_id=['family1','family1','family2']))
    good,bad=select_targets(frame,np.array([.01,.001,-1.]),np.array([-2.,-3.,0.]))
    assert bad==['c']
    assert set(good.role)=={role('family1')}
    assert not {'value','reported_mole_fraction'}&set(frame)


def test_overlap_audit_does_not_request_outcome_columns(tmp_path,monkeypatch):
    from minimol import research_mixture_audit as audit
    from minimol.hub import core
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    monkeypatch.setattr(audit,'WORKSPACE',tmp_path)
    monkeypatch.setattr(audit,'verify',lambda _: (tmp_path,dict(sha256='a'*64)))
    monkeypatch.setattr(audit,'bigsol_verify',lambda _: (tmp_path,{}))
    mixture=pd.DataFrame([dict(SMILES_Solute='CCN',Temperature_K='298.15',SMILES_Solvent1='CCO',SMILES_Solvent2='O',Fraction_Solvent1='.25',Fraction_Solvent2='.75',Fraction_Type='mole',Source='10.1/new',IsPureSolventEndpoint='false')])
    big=pd.DataFrame([dict(SMILES_Solute='CCO',SMILES_Solvent='O',Source='10.1/old')])
    def read(path,**kwargs):
        columns=kwargs['usecols']
        assert not any('Solubility' in col or 'LogS' in col for col in columns)
        return mixture.copy() if Path(path).name=='MixtureSolDB.csv' else big.copy()
    monkeypatch.setattr(audit.pd,'read_csv',read)
    config=tmp_path/'config.json'
    config.write_text(json.dumps(dict(schema='minimol_mixture_overlap_config_v1',source='raw',bigsol_source='big',pins={})))
    result=audit.audit(config,tmp_path/'artifacts/audit')
    assert result['outcomes_decoded'] is False
    assert result['primary_confirmation_ready'] is False
    assert result['family_and_publication_novel_rows']==1
    assert set(COLUMNS)==set(mixture.columns)


def test_neural_symmetry_and_absent_component_boundary():
    import torch

    from minimol.research_mixture_neural import MixtureNet
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model=MixtureNet().eval()
    s,a,b=torch.rand(3,1032),torch.rand(3,1032),torch.rand(3,1032)
    x,t=torch.tensor([.25,.5,.75]),torch.rand(3,2)
    with torch.no_grad():
        first=model(s,a,b,x,t)
        swapped=model(s,b,a,1-x,t)
        boundary=model(s,a,b,torch.ones(3),t)
        changed=model(s,a,b+100,torch.ones(3),t)
    torch.testing.assert_close(first,swapped,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(boundary,changed,atol=1e-6,rtol=1e-6)
    assert sum(p.numel() for p in model.parameters())<250000


def test_api_mass_basis_matches_mole_basis_and_swapped_components():
    import torch

    from minimol.mixture_inference import encode
    state=dict(descriptor_mean=[0.]*8,descriptor_scale=[1.]*8)
    row=dict(solute_smiles='CCN',solvent1_smiles='CCO',solvent2_smiles='O',fraction1=.5,fraction2=.5,fraction_type='mass',temperature_K=298.15)
    first,parts=encode([row],state)
    other,swapped=encode([row|dict(solvent1_smiles='O',solvent2_smiles='CCO')],state)
    torch.testing.assert_close(first,other)
    for key in parts['query']:
        torch.testing.assert_close(parts['query'][key],swapped['query'][key])


@pytest.mark.parametrize('bad',[dict(temperature_K=True),dict(temperature_K=501.),dict(fraction1=1.,fraction2=0.),dict(fraction_type='volume'),dict(extra='ignored')])
def test_api_rejects_bad_or_unsupported_queries(bad):
    from minimol.mixture_inference import encode
    row=dict(solute_smiles='CCN',solvent1_smiles='CCO',solvent2_smiles='O',fraction1=.5,fraction2=.5,fraction_type='mass',temperature_K=298.15)
    with pytest.raises(ValueError):
        encode([row|bad],dict(descriptor_mean=[0.]*8,descriptor_scale=[1.]*8))


def test_loader_keeps_unrequested_roles_closed_and_rejects_target_inputs(tmp_path,monkeypatch):
    from minimol import research_mixture_data as data
    from minimol.tracking import sha256_file
    monkeypatch.setattr(data,'WORKSPACE',tmp_path)
    root=tmp_path/'artifacts/data'
    root.mkdir(parents=True)
    inp=pd.DataFrame(dict(record_id=['a'],solute_smiles=['CCN']))
    lab=pd.DataFrame(dict(record_id=['a'],value=[-2.],reported_mole_fraction=[.01]))
    def save():
        inp.to_parquet(root/'train_inputs.parquet',index=False)
        lab.to_parquet(root/'train_labels.parquet',index=False)
        r=dict(schema='minimol_mixture_data_v1',status='READY_TEST',files={p.name:sha256_file(p) for p in root.glob('*.parquet')})
        (root/'report.json').write_text(json.dumps(r))
    save()
    _,parts=data.load('artifacts/data',('train',))
    assert list(parts)==['train']
    assert parts['train'].value.tolist()==[-2.]
    inp['value']=-2.
    save()
    with pytest.raises(ValueError,match='outcome-derived'):
        data.load('artifacts/data',('train',))
