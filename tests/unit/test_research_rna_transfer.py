import hashlib
import io

import numpy as np
import pandas as pd
import pytest

from minimol import research_rna_transfer as transfer
from minimol.hub import core
from minimol.hub.core import read_json, write_json
from minimol.tracking import sha256_file


def test_exact_and_hamming_one_guards_both_halves_and_direction():
    source = 'A'*50
    rows = [source,'C'+'A'*49,'A'*49+'C','C'+'A'*48+'C','C'*50]
    result = transfer.exclude_neighbors(rows,[source])
    assert result[:3] == ['exact_source_overlap','source_hamming_one','source_hamming_one']
    assert result[3:] == ['eligible_unseen_distance_at_least_two']*2
    assert transfer.exclude_neighbors(['T'*50],[source]) == ['eligible_unseen_distance_at_least_two']
    with pytest.raises(ValueError,match='directional50nt'):
        transfer.exclude_neighbors(['U'*50],[source])


def test_neighbor_index_matches_bruteforce_on_random_mutations():
    rng = np.random.default_rng(11)
    sources = [''.join(rng.choice(list('ACGT'),size=50)) for _ in range(50)]
    rows = []
    for s in sources:
        for positions in [[],[3],[40],[2,31],[4,5]]:
            row = list(s)
            for i in positions:
                row[i] = 'ACGT'[('ACGT'.index(row[i])+1)%4]
            rows.append(''.join(row))
    actual = transfer.exclude_neighbors(rows,sources)
    for row,status in zip(rows,actual,strict=True):
        distance = min(sum(a!=b for a,b in zip(row,s,strict=True)) for s in sources)
        assert status == ('exact_source_overlap' if distance==0 else 'source_hamming_one' if distance==1 else 'eligible_unseen_distance_at_least_two')


def test_target_normalization_uses_correct_accession_and_primary_cell_metadata():
    raw = pd.DataFrame(dict(utr=['A'*50,'C'*50,'G'*50+'BAD'],total_reads=[100,99,500],total=[.00001,.00002,.00003],rl=[2.,3.,4.]))
    frame,audit = transfer.normalize_target(raw)
    assert len(frame)==1 and frame.cell.iloc[0]=='HEK293T'
    assert frame.record_id.iloc[0].startswith('GSM3130435:')
    assert frame.source_id.iloc[0]==transfer.SOURCE_ID and 'split' not in frame
    assert 'split_scope' not in audit and audit['rejected_quality_or_context']==2
    assert audit['read_depth_field']=='total_reads' and not audit['bases_added_or_removed']


def test_fetch_is_hash_pinned_and_preserves_partial_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    payload = b'public-data-fixture'
    monkeypatch.setattr(transfer,'PAYLOAD_BYTES',len(payload))
    monkeypatch.setattr(transfer,'PAYLOAD_SHA',hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(transfer.urllib.request,'urlopen',lambda *a,**k:io.BytesIO(payload))
    out = tmp_path/'data/raw/good'
    assert transfer.fetch(out)['sha256']==hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError,match='preserve existing'):
        transfer.fetch(out)
    monkeypatch.setattr(transfer,'PAYLOAD_SHA','0'*64)
    with pytest.raises(ValueError,match='payload changed'):
        transfer.fetch(tmp_path/'data/raw/bad')
    assert not (tmp_path/'data/raw/bad/download.part').exists()


def test_freeze_happens_without_loading_target_labels(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    reference = tmp_path/'artifacts/reference'
    write_json(reference/'lock.json',{'fixture':True})
    plan = read_json('configs/research/rna_transfer_plan_v3.json')
    plan.update(reference_lock=str(reference),reference_lock_sha256=sha256_file(reference/'lock.json'))
    path = tmp_path/'plan.json'
    write_json(path,plan)
    monkeypatch.setattr(transfer.evaluation,'validate_lock',lambda root:({'families':{'candidate':['a','b','c']},'report_pins':{}},{}))
    monkeypatch.setattr(transfer.pd,'read_csv',lambda *a,**k:pytest.fail('freeze must not open outcomes'))
    out = tmp_path/'artifacts/frozen'
    lock = transfer.freeze(path,out)
    assert not lock['target_labels_read']
    transfer.validate_lock(out)
    write_json(out/'plan.json',plan | dict(training=True))
    with pytest.raises(ValueError,match='lock/code/plan changed'):
        transfer.validate_lock(out)


def test_invalid_fit_plan_is_rejected_before_output(tmp_path):
    plan = read_json('configs/research/rna_transfer_plan_v3.json')
    write_json(tmp_path/'plan.json',plan | dict(calibration=True))
    with pytest.raises(ValueError,match='no-fit'):
        transfer.freeze(tmp_path/'plan.json',tmp_path/'never')
    assert not (tmp_path/'never').exists()


def test_prepare_excludes_all_raw_source_even_when_source_fails_read_qc(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    source=tmp_path/'data/raw/source.csv.gz'
    target=tmp_path/'data/raw/target.csv.gz'
    source.parent.mkdir(parents=True)
    pd.DataFrame(dict(utr=['A'*50+'ATGGGCGAA'],total=[0],rl=[None])).to_csv(source,index=False,compression='gzip')
    pd.DataFrame(dict(utr=['A'*50,'C'+'A'*49,'C'+'A'*48+'C'],total_reads=[100]*3,rl=[1.,2.,3.])).to_csv(target,index=False,compression='gzip')
    monkeypatch.setattr(transfer,'PAYLOAD_SHA',sha256_file(target))
    monkeypatch.setattr(transfer.rna,'PAYLOAD_SHA',sha256_file(source))
    plan=dict(target_payload=str(target),original_payload=str(source),minimum_rows=100)
    monkeypatch.setattr(transfer,'validate_lock',lambda root:({'identity':'fixture'},plan))
    out=tmp_path/'artifacts/prepared'
    result=transfer.prepare(tmp_path/'lock',out)
    assert result['status']=='INSUFFICIENT_UNSEEN_ROWS' and result['rows']==1
    assert result['eligibility_counts']==dict(exact_source_overlap=1,source_hamming_one=1,eligible_unseen_distance_at_least_two=1)
    with pytest.raises(ValueError,match='insufficient unseen'):
        transfer.checked_data(out)


def test_frozen_prediction_scoring_and_integrity_verification(tmp_path,monkeypatch):
    frame=pd.DataFrame(dict(record_id=[f'r{i}' for i in range(6)],group_id=np.arange(6),value=np.arange(6,dtype=float)))
    data=tmp_path/'data'
    write_json(data/'report.json',dict(fixture=True))
    lock={'identity':'fixture','families':{}}
    manifest={'units':'ribosomes_per_mRNA','scope':'unit fixture'}
    monkeypatch.setattr(transfer,'checked_data',lambda root:(lock,manifest,frame))
    predictions=dict(candidate=np.stack([frame.value+1]*3),old_cnn=np.stack([frame.value+2]*3),mlp=np.stack([frame.value+3]*3),ridge=np.stack([frame.value+4]))
    monkeypatch.setattr(transfer,'predict_families',lambda *args:predictions)
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    out=tmp_path/'artifacts/evaluated'
    result=transfer.evaluate(data,out)
    assert result['primary_success'] is True and not result['training'] and not result['calibration']
    assert transfer.verify(out)['rows']==6
    (out/'predictions.parquet').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='predictions changed'):
        transfer.verify(out)
