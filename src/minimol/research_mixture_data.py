"""Measured binary-mixture solubility task; separate from stable-phase single solvent."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_source import FILE, verify
from minimol.tracking import sha256_file


def role(family):
    n=int(hashlib.sha256(('mixture-solubility-v1:'+family).encode()).hexdigest()[:16],16)%100
    return 'holdout' if n<15 else 'validation' if n<30 else 'train'


def select_targets(frame, fraction, reported):
    """Role membership is structure-only; outcome QC never enters prediction inputs."""
    result=frame.copy()
    result['role']=result.family_id.map(role)
    x=np.asarray(fraction,float)
    y=np.asarray(reported,float)
    if len(result)!=len(x) or len(result)!=len(y):
        raise ValueError('aligned target arrays required')
    good=np.isfinite(x)&np.isfinite(y)&(x>0)&(x<=1)
    log=np.full(len(x),np.nan)
    np.log10(x,out=log,where=good)
    good &= np.abs(log-y)<=1e-4
    result['value']=log
    result['reported_mole_fraction']=x
    return result.loc[good].copy(),result.loc[~good,'record_id'].tolist()


def prepare(config,out):
    c=read_json(config)
    if c['schema']!='minimol_mixture_data_config_v1' or c['task']!='binary_mixture_reported_log_mole_fraction':
        raise ValueError('separate measured binary-mixture task required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('frozen mixture dependency changed')
    raw,_=verify(c['source'])
    audit=(WORKSPACE/c['audit']).resolve()
    if not audit.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('audited local metadata required')
    r=read_json(audit/'report.json')
    if r['schema']!='minimol_mixture_overlap_audit_v1' or r['outcomes_decoded']:
        raise ValueError('outcome-blind structural audit required')
    if sha256_file(audit/'metadata.parquet')!=r['files']['metadata.parquet']:
        raise ValueError('audited metadata changed')
    meta=pd.read_parquet(audit/'metadata.parquet')
    frame=meta.loc[~meta.pure_endpoint].copy().reset_index(drop=True)
    # First target decoding occurs after structural role assignment above/in select_targets.
    frame['role']=frame.family_id.map(role)
    labels=pd.read_csv(raw/FILE,usecols=['Solubility(mole_fraction)','LogS(mole_fraction)'],dtype=str,keep_default_na=False)
    selected=labels.iloc[frame.source_row.to_numpy()]
    accepted,bad=select_targets(frame,pd.to_numeric(selected['Solubility(mole_fraction)'],errors='coerce').to_numpy(),
        pd.to_numeric(selected['LogS(mole_fraction)'],errors='coerce').to_numpy())
    if accepted.empty or set(accepted.role)!={'train','validation','holdout'}:
        raise ValueError('nonempty three-way grouped dataset required')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    write_json(out/'target_qc_exclusions.json',dict(record_ids=bad,reason='nonfinite_or_out_of_range_or_inconsistent_reported_log'))
    groups={}
    for name in ['train','validation','holdout']:
        part=accepted.loc[accepted.role==name].drop(columns='role').reset_index(drop=True)
        part.drop(columns=['value','reported_mole_fraction']).to_parquet(out/f'{name}_inputs.parquet',index=False)
        part[['record_id','value','reported_mole_fraction']].to_parquet(out/f'{name}_labels.parquet',index=False)
        groups[name]=dict(rows=len(part),solutes=part.solute_smiles.nunique(),families=part.family_id.nunique(),
            publications=part.publication_id.nunique(),mixtures=len(part[['solvent_a_smiles','solvent_b_smiles']].drop_duplicates()))
    overlap={}
    for a,b in [('train','validation'),('train','holdout'),('validation','holdout')]:
        x,y=accepted.loc[accepted.role==a],accepted.loc[accepted.role==b]
        if set(x.family_id)&set(y.family_id) or set(x.solute_smiles)&set(y.solute_smiles):
            raise ValueError('chemical grouping leaked across roles')
        overlap[a+'_'+b]=len(set(x.publication_id)&set(y.publication_id))
    result=dict(schema='minimol_mixture_data_v1',status='READY_MEASURED_BINARY_MIXTURE_RESEARCH',
        target='log10 reported solute mole fraction;not g/100g or mol/L',rows=len(accepted),roles=groups,
        pure_endpoints_excluded=True,binary_candidate_rows=len(frame),target_qc_excluded=len(bad),
        structure_roles_assigned_before_target_qc=True,target_qc_read_all_roles=True,
        study_independent=False,publication_overlap=overlap,stable_solid_phase_verified=False,
        phase_scope='reported experimental mixture solubility;per-record stable equilibrium phase not established',
        old_bigsol_model_confirmation=False,mixture_models_trained=False,automatic_publication=False,
        files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def load(run,roles=('train','validation')):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('prepared artifact required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_mixture_data_v1' or not r['status'].startswith('READY_'):
        raise ValueError('prepared measured binary task required')
    parts={}
    for name in roles:
        if name not in {'train','validation','holdout'}:
            raise ValueError('known role required')
        frames=[]
        for suffix in ['inputs','labels']:
            p=root/f'{name}_{suffix}.parquet'
            if sha256_file(p)!=r['files'][p.name]:
                raise ValueError('mixture part changed')
            frames.append(pd.read_parquet(p))
        if not np.array_equal(frames[0].record_id,frames[1].record_id):
            raise ValueError('input/label ordering mismatch')
        if {'value','reported_mole_fraction','duplicate_condition_and_value'}&set(frames[0]):
            raise ValueError('outcome-derived column in inputs')
        parts[name]=frames[0].merge(frames[1],on='record_id',validate='1:1')
    return r,parts


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    prepare(args.config,args.out)


if __name__=='__main__':
    main()
