"""Versioned multi-endpoint assembly with a global evaluation scaffold firewall."""
from pathlib import Path

import pandas as pd

from minimol.hub.assembly import audit_and_repair, normalize
from minimol.hub.core import (
    cache_destination,
    catalog,
    digest,
    environment,
    require_usable,
    write_json,
)
from minimol.tracking import sha256_file

DEFAULT_SOURCES = ['tdc.ames','tdc.herg','tdc.solubility_aqsoldb','tdc.lipophilicity_astrazeneca']


def global_firewall(frame):
    """Preserve validation/test; quarantine train overlap across ALL endpoints."""
    held = frame[frame.split != 'train']
    train = frame.split == 'train'
    overlap = train & (frame.entity_id.isin(held.entity_id) | frame.group_id.isin(held.group_id))
    return frame[~overlap].copy(), frame[overlap].copy()


def build(out, *, source_ids=None, seed=11):
    from minimol.hub.core import WORKSPACE

    source_ids = DEFAULT_SOURCES if source_ids is None else source_ids
    if not 2 <= len(source_ids) <= 8 or len(set(source_ids)) != len(source_ids):
        raise ValueError('2..8 distinct reviewed molecular endpoints required')
    out = cache_destination(out,'data/processed')
    entries = catalog()
    frames, sources, audits, payloads = [], [], {}, {}
    for i,name in enumerate(source_ids):
        source = entries[name]
        require_usable(source)
        if source.adapter != 'tdc' or source.domain != 'molecule' or not source.local_path:
            raise ValueError('initial studio supports reviewed local TDC molecular endpoints only')
        payload = WORKSPACE/source.local_path
        before = sha256_file(payload)
        frame,rejects,_ = normalize(source,payload,seed)
        frame,quarantine,audit = audit_and_repair(frame)
        if sha256_file(payload) != before:
            raise ValueError('source changed during ingestion')
        if frame.assay_id.nunique() != 1 or frame.units.nunique() != 1:
            raise ValueError('one explicit assay and native unit per task required')
        frame['task_index'] = i
        frame['record_id'] = name+':'+frame.record_id.astype(str)
        frames.append(frame)
        sources.append(source.model_dump() | dict(task_index=i,units=frame.units.iloc[0],assay_id=frame.assay_id.iloc[0]))
        audits[name] = audit | dict(rejects=rejects,source_quarantine_rows=len(quarantine))
        payloads[name] = dict(path=source.local_path,sha256=before)
    frame,quarantine = global_firewall(pd.concat(frames,ignore_index=True))
    counts = {}
    for source in sources:
        part = frame[frame.task_index == source['task_index']]
        t,v = part[part.split == 'train'],part[part.split == 'validation']
        if len(t)<20 or len(v)<10 or (source['kind']=='binary' and (set(t.value)!={0.,1.} or set(v.value)!={0.,1.})):
            raise ValueError('insufficient development rows/classes after global firewall')
        counts[source['id']] = dict(train=len(t),validation=len(v),test_not_materialized=int((part.split=='test').sum()),
                                    train_groups=t.group_id.nunique(),validation_groups=v.group_id.nunique(),
                                    global_train_quarantine=int((quarantine.task_index==source['task_index']).sum()))
    out.mkdir(parents=True)
    for split in ['train','validation']:
        frame[frame.split==split].to_parquet(out/f'{split}.parquet',index=False)
    quarantine.to_parquet(out/'train_global_quarantine.parquet',index=False)
    write_json(out/'audit.json',dict(per_source=audits,counts=counts,global_train_quarantine=len(quarantine),
                                   validation_rows_modified=False,rc_used=False,
                                   scope='global exact/scaffold quarantine versus source validation/test; acyclic exact fallback, no universal similarity guarantee'))
    manifest = dict(schema='minimol_studio_assembly_v1',sources=sources,payloads=payloads,seed=seed,
                    files={p.name:sha256_file(p) for p in out.iterdir()},counts=counts,
                    test_materialized=False,ingestion_inspected_source_outcomes=True,
                    training_reads_test_labels=False,source_split_status='cached source splits; no official leaderboard claim',
                    source_code_sha256=sha256_file(__file__),
                    normalization_code_sha256=sha256_file(Path(__file__).with_name('assembly.py')),
                    environment=environment(),rights='LOCAL_USE; per-source terms unchanged, no publication approval')
    manifest['identity'] = digest(manifest)
    write_json(out/'manifest.json',manifest)
    return manifest


def load(path):
    root = Path(path).resolve()
    manifest = (root/'manifest.json')
    from minimol.hub.core import read_json

    data = read_json(manifest)
    identity = data.pop('identity')
    if data.get('schema')!='minimol_studio_assembly_v1' or digest(data)!=identity:
        raise ValueError('studio assembly identity mismatch')
    data['identity'] = identity
    for name,sha in data['files'].items():
        file = (root/name).resolve()
        if not file.is_relative_to(root) or sha256_file(file)!=sha:
            raise ValueError('studio assembly file changed or escaped cache')
    return root,data


def development(path):
    root,manifest = load(path)
    train = pd.read_parquet(root/'train.parquet')
    val = pd.read_parquet(root/'validation.parquet')
    if set(train.entity_id)&set(val.entity_id) or set(train.group_id)&set(val.group_id):
        raise ValueError('global development leakage')
    return train,val,manifest
