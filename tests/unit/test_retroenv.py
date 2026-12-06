import json

import pytest
from pydantic import ValidationError

from minimol.data.retroenv import RetroTask, audit_public, load_public_tasks


def task(split='train',identifier='a',smiles='CCO'):
    return {'constraints':{'excluded_stock':[],'forbidden_classes':[]},'max_depth':4,
            'max_routes':5,'min_routes':1,'parent_id':identifier,'schema_version':'retro-task-v2',
            'split':split,'stock_id':'paroutes-archive-leaves','target_smiles':smiles,
            'task_id':identifier,'variant':'standard'}


def test_public_schema_rejects_hidden_answers_and_invalid_limits():
    row = task()
    assert RetroTask.model_validate(row).split=='train'
    with pytest.raises(ValidationError):
        RetroTask.model_validate(dict(row,known_routes=[]))
    with pytest.raises(ValidationError):
        RetroTask.model_validate(dict(row,min_routes=6))
    with pytest.raises(ValidationError):
        RetroTask.model_validate(dict(row,max_depth=True))


def test_public_loader_preserves_split_identity_and_rejects_duplicates(tmp_path):
    directory = tmp_path/'tasks-public'
    directory.mkdir()
    path = directory/'train.jsonl'
    path.write_text(json.dumps(task('validation'))+'\n')
    with pytest.raises(ValueError,match='wrong split'):
        load_public_tasks(tmp_path,'train')
    path.write_text((json.dumps(task())+'\n')*2)
    with pytest.raises(ValueError,match='duplicate'):
        load_public_tasks(tmp_path,'train')


def test_audit_catches_canonical_identity_even_with_different_smiles_and_ids(tmp_path):
    pytest.importorskip('rdkit')
    (tmp_path/'tasks-public').mkdir()
    rows = {'train':task('train','a','CCO'),'validation':task('validation','b','OCC'),
            'test':task('test','c','CCCC'),'heldout':task('heldout','d','c1ccccc1')}
    for split,row in rows.items():
        (tmp_path/'tasks-public'/f'{split}.jsonl').write_text(json.dumps(row)+'\n')
    (tmp_path/'manifest.json').write_text(json.dumps({'splits':{s:{'tasks':1} for s in rows},
                                                    'leakage':{'generic_scaffolds':[]}}))
    report = audit_public(tmp_path,{'revision':'test','split_counts':dict.fromkeys(rows,1)})
    assert report['status']=='PUBLIC_TARGET_AUDIT_FAIL'
    assert any(f['kind']=='cross_split_canonical_target' for f in report['failures'])
    assert not report['private_routes_read'] and not report['training_ready']
