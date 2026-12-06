import json

import pandas as pd

from minimol.data.decision_evidence import build_evidence
from minimol.decision_lora import fingerprint, load_records


def test_measured_import_excludes_official_test_and_preserves_units(tmp_path):
    data=tmp_path/'data.parquet'
    rows=[]
    for i in range(3):
        for j,assay in enumerate(('K562','HepG2','SK-N-SH')):
            rows.append({'sequence_hash':f's{i}','assay':assay,'split':'train',
                         'y_log2fc':float(j)+i*.1,'y_se':.1,'valid_y':True})
    rows.append({**rows[0],'sequence_hash':'closed-test','split':'test','y_log2fc':999.})
    pd.DataFrame(rows).to_parquet(data,index=False)
    directory=tmp_path/'split'
    directory.mkdir()
    assignments=directory/'assignments.parquet'
    pd.DataFrame({'sequence_hash':['s0','s1','s2'],'locus_group':['g0','g1','g2'],
                  'partition':['inner_train','development','calibration']}).to_parquet(assignments,index=False)
    (directory/'manifest.json').write_text(json.dumps({'version':'malinois_inner_v2','data_sha256':fingerprint(data),
        'assignments_file':assignments.name,'assignments_sha256':fingerprint(assignments),'interval_assumption':'fixture'}))
    report=build_evidence(data,directory,tmp_path/'out',train_groups=1,development_groups=1,calibration_groups=1)
    records=load_records(tmp_path/'out/train_dev_cal.jsonl')
    assert len(records)==9 and report['test_used'] is False
    assert all('closed-test' not in r.entity_ids[0] for r in records)
    assert all(r.units=='log2 fold change' and r.license_status=='LOCAL_USE' for r in records)
    for record in records:
        gold=next(o.value for o in record.options if o.code==record.answer)
        if record.task=='measured_assay_choice':
            assert gold=='SK-N-SH'
        if record.task=='measured_threshold_boolean':
            assert gold is False
