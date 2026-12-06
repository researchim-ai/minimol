"""Synthetic fixtures verify mechanics only; real quality lives in run reports."""
import io

import numpy as np
import pandas as pd
import pytest

from minimol.hub import core, rna
from minimol.hub.assembly import load_assembly
from minimol.hub.core import Source, digest, export_recipe, make_lock, write_json
from minimol.tracking import sha256_file


def rna_source():
    return Source(id=rna.SOURCE_ID, domain='sequence', title='fixture', url=rna.URL,
                  citation='synthetic mechanics fixture', version='fixture-v1', license='fixture',
                  decision='LOCAL_USE', license_evidence='unit test', adapter='geo_utr', endpoint='mean_ribosome_load')


def test_rna_direction_quality_conflicts_and_deterministic_split():
    rng = np.random.default_rng(7)
    seqs = [''.join(rng.choice(list('ACGT'),50)) for _ in range(120)]
    raw = pd.DataFrame(dict(utr=[s+'ATGGGCGAA' for s in seqs],total=100,rl=np.arange(120)%10+.1))
    extra = pd.DataFrame([dict(utr=raw.utr[0],total=100,rl=9.9),
                          dict(utr=raw.utr[1],total=99,rl=2.),dict(utr='N'*50+'ATGGGCGAA',total=100,rl=2.)])
    frame,audit = rna.normalize(pd.concat([raw,extra],ignore_index=True))
    assert audit['conflicting_rows_quarantined'] == 2
    assert audit['rejected_quality_or_context'] == 2
    assert not (frame.sequence == seqs[0]).any()
    other,_ = rna.normalize(pd.concat([raw,extra],ignore_index=True).sample(frac=1,random_state=99))
    assert dict(zip(frame.sequence,frame.split,strict=True)) == dict(zip(other.sequence,other.split,strict=True))
    assert frame.entity_id.nunique() == len(frame)
    assert set(frame.split) == {'train','validation','test'}
    x = rna.features(['A'*49+'C','C'+'A'*49]).toarray()
    assert x.shape == (2,520) and not np.array_equal(x[0],x[1])
    with pytest.raises(ValueError,match='50 ACGT'):
        rna.features(['A'*49+'U'])


def test_rna_full_build_recipe_and_reload_with_test_firewall(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    rng = np.random.default_rng(8)
    seqs = [''.join(rng.choice(list('ACGT'),50)) for _ in range(120)]
    raw = pd.DataFrame(dict(utr=[s+'ATGGGCGAA' for s in seqs],total=100,rl=[1+s.count('G')/10 for s in seqs]))
    payload = tmp_path/'data/raw/fixture.csv.gz'
    payload.parent.mkdir(parents=True)
    raw.to_csv(payload,index=False,compression='gzip')
    monkeypatch.setattr(rna,'PAYLOAD_SHA',sha256_file(payload))
    lock = tmp_path/'data/raw/rna.lock.json'
    make_lock(rna_source(),payload,lock)
    recipe = tmp_path/'configs/hub/recipes/rna.json'
    export_recipe(lock,recipe)
    assembly = tmp_path/'data/processed/rna'
    manifest = rna.assemble(recipe,assembly)
    assert manifest['test_materialized'] is False and not (assembly/'test.parquet').exists()
    assert load_assembly(assembly)[1]['identity'] == manifest['identity']
    original = pd.read_parquet

    def guarded(path,*a,**kw):
        assert not str(path).endswith('test.parquet')
        return original(path,*a,**kw)

    monkeypatch.setattr(pd,'read_parquet',guarded)
    out = tmp_path/'artifacts/rna'
    report = rna.baseline(assembly,out)
    assert report['metrics']['mae'] < report['constant_mae']
    assert report['test_labels_read'] is False
    assert rna.predict(out,[dict(sequence=seqs[0])])[0]['units'] == 'ribosomes_per_mRNA'
    with pytest.raises(ValueError,match='chemistry'):
        rna.predict(out,[dict(sequence=seqs[0],chemistry='m1pseudo')])
    with pytest.raises(ValueError,match='pin changed'):
        rna.assemble(recipe,tmp_path/'data/processed/wrong',seed=12)
    (out/'model.joblib').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='model changed'):
        rna.predict(out,[dict(sequence=seqs[0])])


def test_rna_fetch_rejects_changed_upstream_and_cleans_partial(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    monkeypatch.setattr(rna.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(b'changed'))
    out = tmp_path/'data/raw/download'
    with pytest.raises(ValueError,match='changed'):
        rna.fetch(rna_source(),out)
    assert not (out/'download.part').exists()
    assert not (out/'provenance.json').exists()


def test_neural_actual_updates_reload_reference_and_test_guards(tmp_path,monkeypatch):
    from minimol.hub.learning import train_baseline
    from minimol.hub.neural import predict, train

    monkeypatch.setattr(core,'WORKSPACE',tmp_path)
    root = tmp_path/'data/processed/fixture'
    root.mkdir(parents=True)
    source = Source(id='tdc.fixture', domain='molecule', title='fixture', url='https://example.org',
                    citation='synthetic fixture', version='v1', license='fixture', decision='LOCAL_USE',
                    license_evidence='unit test', adapter='tdc', endpoint='fixture', kind='binary', metric='roc-auc')
    for split,start,n in [('train',1,20),('validation',21,8)]:
        pd.DataFrame([dict(record_id=f'r{i}',entity_id=f'e{i}',group_id=f'g{i}',
                           smiles='C'*i,assay_id='fixture',value=float(i%2))
                      for i in range(start,start+n)]).to_parquet(root/f'{split}.parquet',index=False)
    (root/'test.parquet').write_bytes(b'never parse sealed test')
    manifest = dict(schema='minimol_assembly_v1',source=source.model_dump(),units=['binary'],binding_scope=None,
                    files={p.name:sha256_file(p) for p in root.iterdir()})
    manifest['identity'] = digest(manifest)
    write_json(root/'manifest.json',manifest)
    original = pd.read_parquet

    def guarded(path,*a,**kw):
        assert not str(path).endswith('test.parquet')
        return original(path,*a,**kw)

    monkeypatch.setattr(pd,'read_parquet',guarded)
    reference = tmp_path/'artifacts/linear'
    train_baseline(root,reference)
    out = tmp_path/'artifacts/neural'
    report = train(root,out,reference=reference,max_epochs=2,seconds=30)
    assert report['learned_parameters'] == 561153
    assert len(report['history']) == 2 and report['test_labels_read'] is False
    assert 0 < predict(out,[dict(smiles='CCO')])[0]['prediction'] < 1
    incomplete = train(root,tmp_path/'artifacts/interrupted',reference=reference,seconds=.000001)
    assert incomplete['status'] == 'INCOMPLETE_NO_FULL_EPOCH'
    assert incomplete['test_labels_read'] is False and 'last.pt' in incomplete['files']
    with pytest.raises(ValueError,match='assay'):
        predict(out,[dict(smiles='CCO',assay_id='other')])
    (out/'model.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='model changed'):
        predict(out,[dict(smiles='CCO')])
