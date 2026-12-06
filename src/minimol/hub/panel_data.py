"""Original NIH Tox21 training archive; no original test/final acquisition."""
import collections
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from minimol.hub.assembly import molecule
from minimol.hub.core import cache_destination, digest, environment, read_json, write_json
from minimol.tracking import sha256_file

URL='https://tripod.nih.gov/tox21/challenge/download?id=tox21_10k_data_allsdf&sec='
ARCHIVE_SHA='024a3ae2690bcd4a593e6e0b10b455470b9bcb1d8f299dd36f220a250181517b'
ARCHIVE_BYTES=2627177
MEMBER='tox21_10k_data_all.sdf'
ASSAYS=['NR-AR','NR-AhR','NR-AR-LBD','NR-ER','NR-ER-LBD','NR-Aromatase','NR-PPAR-gamma',
        'SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53']
TRIAGE_ASSAYS=['SR-ARE','SR-MMP','SR-p53']
SOURCE_ID='nih.tox21_training2014'


def fetch(out):
    out=cache_destination(out,'data/raw')
    out.mkdir(parents=True)
    temp=out/'download.part'
    target=out/'official_training.zip'
    size=0
    try:
        req=urllib.request.Request(URL,headers={'User-Agent':'Minimol-DataHub/1.0'})
        with urllib.request.urlopen(req,timeout=30) as response,temp.open('wb') as handle:
            while block:=response.read(1024*1024):
                size+=len(block)
                if size>ARCHIVE_BYTES:
                    raise ValueError('Tox21 payload exceeds reviewed pinned size')
                handle.write(block)
        if size!=ARCHIVE_BYTES or sha256_file(temp)!=ARCHIVE_SHA:
            raise ValueError('Tox21 upstream changed; review a new source revision')
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
    result=dict(source_id=SOURCE_ID,url=URL,sha256=ARCHIVE_SHA,bytes=size,status='FETCHED_PINNED_TRAINING_ONLY',
                original_test_downloaded=False,terms='LOCAL_USE: LICENSES/Tox21_Training_Panel_Attribution.md')
    write_json(out/'provenance.json',result)
    return result


def merge_records(records,seed=11):
    """Union measured labels per canonical entity; discordant assay cells stay unknown."""
    grouped={}
    for r in records:
        if len(r['labels'])!=len(ASSAYS) or any(v is not None and v not in (0,1) for v in r['labels']):
            raise ValueError('explicit binary or missing labels required')
        group=grouped.setdefault(r['entity_id'],dict(smiles=r['smiles'],entity_id=r['entity_id'],group_id=r['group_id'],
                                                    source_record_ids=[],values=[set() for _ in ASSAYS]))
        if group['smiles']!=r['smiles'] or group['group_id']!=r['group_id']:
            raise ValueError('canonical identity/context collision')
        group['source_record_ids'].append(r['source_record_id'])
        for j,value in enumerate(r['labels']):
            if value is not None:
                group['values'][j].add(int(value))
    rows=[]
    conflicts=collections.Counter()
    empty=0
    for g in grouped.values():
        values=g.pop('values')
        for j,observed in enumerate(values):
            if len(observed)>1:
                conflicts[ASSAYS[j]]+=1
            g[ASSAYS[j]]=float(next(iter(observed))) if len(observed)==1 else np.nan
        if all(not np.isfinite(g[a]) for a in ASSAYS):
            empty+=1
            continue
        bucket=int(hashlib.sha256(f'{seed}:{g["group_id"]}'.encode()).hexdigest()[:12],16)%100
        g['split']='train' if bucket<65 else 'calibration' if bucket<80 else 'validation' if bucket<90 else 'heldout'
        g['record_id']='tox21:'+g['entity_id']
        rows.append(g)
    return pd.DataFrame(rows),dict(conflicting_cells_by_assay=dict(conflicts),empty_entities_removed=empty,
                                    duplicate_source_rows_merged=len(records)-len(grouped),conflicts_averaged=False)


def normalize(archive,seed=11):
    records=[]
    rejects=collections.Counter()
    raw=0
    with zipfile.ZipFile(archive) as z:
        if z.namelist()!=[MEMBER] or z.getinfo(MEMBER).file_size>64*1024*1024:
            raise ValueError('unexpected archive members/expanded size')
        with z.open(MEMBER) as handle:
            for i,mol in enumerate(Chem.ForwardSDMolSupplier(handle)):
                raw+=1
                if mol is None:
                    rejects['invalid_sdf_record']+=1
                    continue
                try:
                    smiles,identity,group=molecule(Chem.MolToSmiles(mol,isomericSmiles=True))
                except ValueError:
                    rejects['unsupported_structure']+=1
                    continue
                labels=[]
                for assay in ASSAYS:
                    value=mol.GetProp(assay).strip() if mol.HasProp(assay) else ''
                    labels.append(int(value) if value in {'0','1'} else None)
                    if value not in {'','0','1'}:
                        rejects['unusable_nonbinary_assay_value']+=1
                records.append(dict(smiles=smiles,entity_id=identity,group_id=group,labels=labels,
                                    source_record_id=f'{i}|'+(mol.GetProp('_Name') if mol.HasProp('_Name') else 'unnamed')))
    frame,audit=merge_records(records,seed)
    return frame,audit|dict(raw_sdf_records=raw,rejects=dict(rejects),valid_source_records=len(records),
                            missing_is_negative=False,source_outcomes_inspected_for_qc=True)


def build(archive,out,*,seed=11):
    from minimol.hub.core import WORKSPACE, catalog, require_usable

    archive=Path(archive).resolve()
    if not archive.is_relative_to((WORKSPACE/'data').resolve()) or sha256_file(archive)!=ARCHIVE_SHA:
        raise ValueError('reviewed Tox21 training archive SHA/cache location required')
    source=catalog()[SOURCE_ID]
    require_usable(source)
    if source.url!=URL or source.adapter!='tox21_panel':
        raise ValueError('reviewed Tox21 source mismatch')
    out=cache_destination(out,'data/processed')
    frame,audit=normalize(archive,seed)
    counts={}
    for split,rows in frame.groupby('split'):
        complete=rows[TRIAGE_ASSAYS].notna().all(axis=1)
        counts[split]=dict(molecules=len(rows),groups=int(rows.group_id.nunique()),
                           observed_labels=int(rows[ASSAYS].notna().to_numpy().sum()),complete_triage_molecules=int(complete.sum()),
                           complete_triage_groups=int(rows.loc[complete,'group_id'].nunique()),
                           per_assay={a:dict(observed=int(rows[a].notna().sum()),positive=int(rows[a].eq(1).sum())) for a in ASSAYS})
    for split in ['train','calibration','validation']:
        if counts.get(split,{}).get('molecules',0)<50:
            raise ValueError('insufficient grouped development data')
    out.mkdir(parents=True)
    for split in ['train','calibration','validation']:
        frame[frame.split==split].sort_values('entity_id').to_parquet(out/f'{split}.parquet',index=False)
    write_json(out/'audit.json',audit)
    manifest=dict(schema='minimol_tox21_panel_v1',source=source.model_dump(),assays=ASSAYS,triage_assays=TRIAGE_ASSAYS,seed=seed,
                  archive_sha256=ARCHIVE_SHA,payload=str(archive.relative_to(WORKSPACE)),counts=counts,
                  files={p.name:sha256_file(p) for p in out.iterdir()},
                  split_policy='own scaffold hash65train/15calibration/10validation/10heldout inside official training archive',
                  source_official_test_downloaded=False,heldout_materialized=False,official_leaderboard_claim=False,
                  cell_conflicts='unknown mask, not mean/vote/zero',units='binary_in_vitro_assay_activity_not_clinical_toxicity',
                  code_hashes={str(p.relative_to(WORKSPACE)):sha256_file(p) for p in [Path(__file__),WORKSPACE/'src/minimol/data/standardize.py',WORKSPACE/'src/minimol/hub/assembly.py']},
                  environment=environment(),rights='LOCAL_USE; no redistribution/weight release approval')
    manifest['identity']=digest(manifest)
    write_json(out/'manifest.json',manifest)
    return manifest


def load(assembly):
    root=Path(assembly).resolve()
    m=read_json(root/'manifest.json')
    identity=m.pop('identity')
    if m.get('schema')!='minimol_tox21_panel_v1' or digest(m)!=identity:
        raise ValueError('panel identity mismatch')
    m['identity']=identity
    for name,sha in m['files'].items():
        file=(root/name).resolve()
        if not file.is_relative_to(root) or sha256_file(file)!=sha:
            raise ValueError('panel file changed or escaped assembly')
    return root,m


def development(assembly):
    root,m=load(assembly)
    parts={s:pd.read_parquet(root/f'{s}.parquet') for s in ['train','calibration','validation']}
    for a,b in [('train','calibration'),('train','validation'),('calibration','validation')]:
        if set(parts[a].entity_id)&set(parts[b].entity_id) or set(parts[a].group_id)&set(parts[b].group_id):
            raise ValueError('panel grouped development leakage')
    return parts,m
