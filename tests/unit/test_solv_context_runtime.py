import numpy as np
import pandas as pd
import pytest

from minimol.research_solv_context import representation
from minimol.research_solv_context_assess import interval
from minimol.solv_context_runtime import encode


def test_runtime_features_match_training_without_targets():
    train = pd.DataFrame(dict(solute_smiles=['CCO','CCN'],solvent_smiles=['O','CCO'],temperature_K=[298.,320.],value=[-2.,-3.]))
    x, parts, state = representation({'train':train})
    rows = train[['solute_smiles','solvent_smiles','temperature_K']].to_dict('records')
    other, part = encode(rows,state)
    np.testing.assert_array_equal(x,other)
    for key in parts['train']:
        np.testing.assert_array_equal(parts['train'][key],part[key])


@pytest.mark.parametrize('bad', [True, float('nan'), 199., 501., '298'])
def test_runtime_rejects_bad_temperature(bad):
    with pytest.raises(ValueError):
        encode([dict(solute_smiles='CCO',solvent_smiles='O',temperature_K=bad)],{})


def test_runtime_rejects_invalid_or_extra_inputs():
    for row in [dict(solute_smiles='',solvent_smiles='O',temperature_K=298.),
                dict(solute_smiles='CCO',solvent_smiles='O',temperature_K=298.,value=-2.)]:
        with pytest.raises(ValueError):
            encode([row],{})


def test_cluster_bootstrap_preserves_paired_errors_and_repeated_rows():
    y=np.zeros(4)
    assert interval(y,np.ones(4),np.ones(4)*2,np.array(['a','a','a','b']))==[-1.,-1.]


def test_inner_folds_are_family_grouped_and_order_independent():
    from minimol.research_solv_context_folds import assignment
    frame=pd.DataFrame(dict(record_id=[str(i) for i in range(90)],family_id=[f'family{i//3}' for i in range(90)]))
    a=assignment(frame)
    b=assignment(frame.sample(frac=1,random_state=11))
    assert a.groupby('family_id').fold.nunique().max()==1
    assert a.set_index('record_id').fold.to_dict()==b.set_index('record_id').fold.to_dict()
    assert set(a.fold)=={0,1,2}
