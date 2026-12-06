"""Sample2019 unmodified eGFP replicate2; directional 50nt RNA, MRL labels."""
import hashlib
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

from minimol.hub.assembly import load_assembly
from minimol.hub.core import (
    cache_destination,
    digest,
    environment,
    load_lock,
    read_json,
    require_usable,
    write_json,
)
from minimol.tracking import sha256_file

URL = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130436/suppl/GSM3130436_egfp_unmod_2.csv.gz'
PAYLOAD_SHA = '0a067d1a053bd39ccdd12515205138fcd2365e703a01292e8dc40cc78188d85f'
PAYLOAD_BYTES = 32042743
SOURCE_ID = 'geo.sample2019_egfp_unmod_rep2'
ASSAY = 'GSM3130436|HEK293|eGFP|unmodified_U'


def pin():
    return dict(rna_builder_sha256=sha256_file(__file__), minimum_total_reads=100,
                utr_length=50, cds_suffix='ATGGGCGAA', replicate='GSM3130436', chemistry='unmodified_U')


def fetch(source, out):
    require_usable(source)
    if source.id != SOURCE_ID or source.url != URL or source.adapter != 'geo_utr':
        raise ValueError('only the reviewed, pinned unmodified eGFP replicate2 is supported')
    out = cache_destination(out, 'data/raw')
    out.mkdir(parents=True)
    temp = out/'download.part'
    target = out/URL.rsplit('/',1)[1]
    try:
        with urllib.request.urlopen(URL, timeout=30) as response, temp.open('wb') as handle:
            size = 0
            while block := response.read(1024*1024):
                size += len(block)
                if size > PAYLOAD_BYTES:
                    raise ValueError('upstream file exceeds pinned size')
                handle.write(block)
        if size != PAYLOAD_BYTES or sha256_file(temp) != PAYLOAD_SHA:
            raise ValueError('upstream content changed; review new source revision')
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
    report = dict(source_id=source.id, url=URL, bytes=size, sha256=PAYLOAD_SHA, payload=str(target),
                  status='DOWNLOADED_PINNED_SOURCE', terms=source.license, decision=source.decision)
    write_json(out/'provenance.json', report)
    return report


def normalize(raw, seed=11):
    if not {'utr','total','rl'} <= set(raw):
        raise ValueError('expected original GEO columns utr,total,rl')
    seq = raw.utr.astype(str)
    total = pd.to_numeric(raw.total, errors='coerce')
    value = pd.to_numeric(raw.rl, errors='coerce')
    valid = seq.str.fullmatch('[ACGT]{50}ATGGGCGAA') & np.isfinite(total) & (total >= 100) & np.isfinite(value) & value.between(0,11)
    frame = pd.DataFrame(dict(sequence=seq[valid].str[:50], value=value[valid], total_reads=total[valid]))
    # DNA spelling retained as an explicit representation; no reverse complements.
    frame['entity_id'] = frame.sequence.map(lambda s:'rna:'+hashlib.sha256(s.encode()).hexdigest())
    conflicting = frame.groupby('entity_id').value.nunique()
    bad = set(conflicting[conflicting > 1].index)
    n_conflicting = int(frame.entity_id.isin(bad).sum())
    before = len(frame)
    frame = frame[~frame.entity_id.isin(bad)].drop_duplicates('entity_id').copy()
    redundant = before-n_conflicting-len(frame)
    frame['group_id'] = frame.entity_id
    frame['split'] = frame.entity_id.map(lambda s: int(hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest()[:12],16)%100)
    frame['split'] = frame['split'].map(lambda b:'train' if b < 80 else 'validation' if b < 90 else 'test')
    frame['record_id'] = 'GSM3130436:'+frame.entity_id
    for key,val in dict(assay_id=ASSAY, endpoint='mean_ribosome_load',
                        units='ribosomes_per_mRNA', label_kind='experimental_fit', relation='=',
                        reference_sequence=None, smiles=None, target_id=None, target_sequence=None,
                        source_id=SOURCE_ID, source_version='GSM3130436-2018-05-03-sha256-0a067d1a053b',
                        chemistry='unmodified_U', sequence_alphabet='ACGT spelling of directional RNA',
                        cds_context='ATGGGCGAA', cell='HEK293').items():
        frame[key] = val
    audit = dict(raw_rows=len(raw), rejected_quality_or_context=int((~valid).sum()),
                 conflicting_rows_quarantined=n_conflicting, exact_duplicate_rows_removed=redundant,
                 minimum_total_reads=100, rc_equivalence=False, seed=seed,
                 split_scope='exact directional sequence hash80/10/10; no homology/near-neighbor guarantee; not author split',
                 replicate_pooling=False, chemistry_pooling=False, full_utr_or_endogenous_claim=False)
    return frame.reset_index(drop=True), audit


def assemble(lock_path, out, *, include_test=False, seed=11):
    recipe = read_json(lock_path)
    if recipe.get('schema') == 'minimol_recipe_v1':
        if recipe['seed'] != seed or recipe['include_test'] != include_test or recipe.get('preprocessing') != pin():
            raise ValueError('RNA recipe flags or builder pin changed')
    source,payload,lock = load_lock(lock_path)
    if source.id != SOURCE_ID or source.adapter != 'geo_utr' or lock['sha256'] != PAYLOAD_SHA:
        raise ValueError('only reviewed pinned RNA payload supported')
    out = cache_destination(out, 'data/processed')
    frame,audit = normalize(pd.read_csv(payload, usecols=['utr','total','rl']), seed)
    if min(frame.split.value_counts().get(s,0) for s in ['train','validation','test']) < 2:
        raise ValueError('insufficient RNA groups')
    out.mkdir(parents=True)
    kept = frame if include_test else frame[frame.split != 'test']
    for split,rows in kept.groupby('split'):
        rows.to_parquet(out/f'{split}.parquet', index=False)
    write_json(out/'audit.json',audit)
    write_json(out/'source.lock.json',lock)
    files = {p.name:sha256_file(p) for p in out.iterdir() if p.is_file()}
    manifest = dict(schema='minimol_assembly_v1', source=source.model_dump(), source_lock_identity=lock['identity'],
                    source_payload_sha256=lock['sha256'], files=files, seed=seed, preprocessing=pin(),
                    split_counts={str(k):int(v) for k,v in kept.split.value_counts().items()},
                    excluded_test_rows=int((frame.split == 'test').sum()) if not include_test else 0,
                    test_materialized=include_test, test_used_for_training=False, ingestion_inspected_source_outcomes=True,
                    split_policy=audit['split_scope'], units=['ribosomes_per_mRNA'], endpoints=['mean_ribosome_load'],
                    label_kinds=['experimental_fit'], binding_scope=None, biopolymer='RNA',
                    scope='random50nt upstream region in fixed HEK293/eGFP context; not human transcript generalization',
                    rights='LOCAL_USE under GEO terms; no redistribution/model release approval', environment=environment())
    manifest['identity'] = digest(manifest)
    write_json(out/'manifest.json',manifest)
    return manifest


def features(sequences):
    # Position one-hot + exact3/4mer frequencies. Direction preserved, no fitted vocabulary.
    seqs = list(sequences)
    if not seqs or any(len(s) != 50 or set(s)-set('ACGT') for s in seqs):
        raise ValueError('exactly 50 ACGT bases of RNA in DNA spelling required')
    lookup = np.full(256,-1,dtype=np.int16)
    lookup[np.frombuffer(b'ACGT',dtype=np.uint8)] = np.arange(4)
    bases = lookup[np.frombuffer(''.join(seqs).encode(),dtype=np.uint8)].reshape(-1,50)
    n = len(bases)
    rows = np.repeat(np.arange(n),50)
    cols = (bases+4*np.arange(50)).ravel()
    x = sparse.csr_matrix((np.ones(n*50,dtype=np.float32),(rows,cols)),shape=(n,200))
    blocks = [x]
    for k in (3,4):
        code = sum(bases[:,j:50-k+1+j]*(4**(k-1-j)) for j in range(k))
        blocks.append(sparse.csr_matrix((np.full(code.size,1/(51-k),dtype=np.float32),
                      (np.repeat(np.arange(n),51-k),code.ravel())),shape=(n,4**k)))
    return sparse.hstack(blocks,format='csr')


def baseline(assembly, out):
    root,manifest = load_assembly(assembly)
    if manifest.get('biopolymer') != 'RNA' or manifest['source']['id'] != SOURCE_ID:
        raise ValueError('reviewed RNA assembly required')
    out = cache_destination(out,'artifacts')
    train = pd.read_parquet(root/'train.parquet')
    val = pd.read_parquet(root/'validation.parquet')
    if set(train.entity_id)&set(val.entity_id):
        raise ValueError('RNA identity leakage')
    x,vx = features(train.sequence),features(val.sequence)
    model = Ridge(alpha=1.,solver='lsqr',tol=1e-6,max_iter=1000).fit(x,train.value)
    pred = model.predict(vx)
    y = val.value.to_numpy()
    if not np.isfinite(pred).all():
        raise ValueError('nonfinite RNA predictions')
    constant = np.median(train.value)
    out.mkdir(parents=True)
    joblib.dump(model,out/'model.joblib')
    pd.DataFrame(dict(record_id=val.record_id, entity_id=val.entity_id, group_id=val.group_id,
                      target=y,prediction=pred)).to_parquet(out/'validation_predictions.parquet',index=False)
    from minimol.hub.learning import bootstrap_delta
    report = dict(schema='minimol_rna_ridge_v1', status='COMPLETED_DEVELOPMENT_BASELINE',
                  source=manifest['source'], assembly_identity=manifest['identity'], train_rows=len(train), validation_rows=len(val),
                  units='ribosomes_per_mRNA', learned_parameters=int(model.coef_.size+1),
                  feature_schema='directional50nt positional1hot200 +3mer64 +4mer256 frequency',
                  metrics=dict(mae=float(mean_absolute_error(y,pred)), rmse=float(np.sqrt(np.mean((y-pred)**2))),
                               spearman=float(spearmanr(y,pred).statistic), r2=float(r2_score(y,pred))),
                  constant_mae=float(np.abs(y-constant).mean()),
                  comparison=bootstrap_delta(np.abs(y-pred),np.abs(y-constant),val.group_id.to_numpy()),
                  selection='fixed Ridge alpha1; no hyperparameter search; full prepared train; no label scaling',
                  test_labels_read=False, code_sha256=sha256_file(__file__), environment=environment(),
                  scope='LOCAL_USE development; not Optimus5Prime/author benchmark or neural release',
                  files={name:sha256_file(out/name) for name in ['model.joblib','validation_predictions.parquet']})
    write_json(out/'report.json',report)
    if not np.allclose(pred[:8],[r['prediction'] for r in predict(out,[dict(sequence=s) for s in val.sequence.iloc[:8]])]):
        raise ValueError('RNA inference parity failed')
    return report


def predict(run,records):
    run = Path(run)
    report = read_json(run/'report.json')
    if report.get('schema') != 'minimol_rna_ridge_v1' or sha256_file(__file__) != report['code_sha256']:
        raise ValueError('RNA runtime changed or unsupported model')
    if sha256_file(run/'model.joblib') != report['files']['model.joblib']:
        raise ValueError('RNA model changed')
    for r in records:
        if (r.get('chemistry','unmodified_U') != 'unmodified_U' or r.get('assay_id',ASSAY) != ASSAY
                or r.get('cell','HEK293') != 'HEK293' or r.get('cds_context','ATGGGCGAA') != 'ATGGGCGAA'):
            raise ValueError('unknown RNA chemistry/assay')
    values = joblib.load(run/'model.joblib').predict(features([r['sequence'] for r in records]))
    return [dict(id=str(r.get('id',i)),prediction=float(v),units='ribosomes_per_mRNA',
                 kind='model_prediction_not_measurement',assay_id=ASSAY,chemistry='unmodified_U')
            for i,(r,v) in enumerate(zip(records,values,strict=True))]
