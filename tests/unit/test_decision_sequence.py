import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from minimol.data.decision_sequence import build_sequence
from minimol.decision_lora import Option, fingerprint, load_records
from minimol.evaluation.sequence_decisions import probabilities


def test_raw_sequence_state_cannot_contain_measured_targets(tmp_path):
    data=tmp_path/'data.parquet'
    rows=[]
    sequences=['ACGT'*49+suffix for suffix in ['AAAA','AAAC','AAAG']]
    for i,sequence in enumerate(sequences):
        for j,assay in enumerate(('K562','HepG2','SK-N-SH')):
            rows.append({'sequence_hash':f's{i}','sequence':sequence,'assay':assay,'split':'train',
                         'y_log2fc':float(j)+i*.1,'valid_y':True})
    rows.append({**rows[0],'sequence_hash':'closed-test','split':'test','y_log2fc':999.})
    pd.DataFrame(rows).to_parquet(data,index=False)
    directory=tmp_path/'split'
    directory.mkdir()
    assignments=directory/'assignments.parquet'
    pd.DataFrame({'sequence_hash':['s0','s1','s2'],'locus_group':['g0','g1','g2'],
                  'partition':['inner_train','development','calibration']}).to_parquet(assignments,index=False)
    (directory/'manifest.json').write_text(json.dumps({'version':'malinois_inner_v2','data_sha256':fingerprint(data),
        'assignments_file':assignments.name,'assignments_sha256':fingerprint(assignments),'interval_assumption':'fixture'}))
    report=build_sequence(data,directory,tmp_path/'out',train_groups=1,development_groups=1,calibration_groups=1)
    records=load_records(tmp_path/'out/train_dev_cal.jsonl')
    assert len(records)==21 and report['test_used'] is False
    assert all(set(r.state)=={'sequence','assays','activity_threshold','evidence_kind'} for r in records)
    assert all(r.track=='sequence_prediction' for r in records)
    assert len({r.group_id for r in records})==3
    assert all('closed-test' not in r.entity_ids[0] for r in records)


def test_encoder_probabilities_are_typed_normalized_and_monotone():
    options=[Option(code='A',value=False,description='no'),Option(code='B',value=True,description='yes')]
    record=SimpleNamespace(task='raw_threshold_K562',kind='boolean',state={'activity_threshold':.5},options=options)
    mu=np.array([1.,0.,-1.])
    scale=np.ones(3)*.5
    low=probabilities(record,mu,scale,['K562','HepG2','SK-N-SH'],1.)
    record.state['activity_threshold']=1.5
    high=probabilities(record,mu,scale,['K562','HepG2','SK-N-SH'],1.)
    assert sum(low)==pytest.approx(1.) and low[1]>high[1]
    record.kind='ordinal_score'
    record.task='raw_ordinal_K562'
    record.options=[Option(code=chr(65+i),value=v,description=v) for i,v in enumerate(['low','medium','high'])]
    bins=probabilities(record,mu,scale,['K562','HepG2','SK-N-SH'],1.)
    assert sum(bins)==pytest.approx(1.) and min(bins)>=0
