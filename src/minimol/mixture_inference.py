"""Portable symmetric mixture research bundle; no source tables required at inference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import structure
from minimol.research_mixture_audit import composition
from minimol.research_mixture_neural import MixtureNet
from minimol.research_mixture_neural import predict as model_predict
from minimol.runtime import code_file
from minimol.tracking import sha256_file

KEYS={'solute_smiles','solvent1_smiles','solvent2_smiles','fraction1','fraction2','fraction_type','temperature_K'}


def encode(rows,state):
    if not isinstance(rows,list) or not rows:
        raise ValueError('nonempty list required')
    clean=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)!=KEYS:
            raise ValueError('exact mixture input fields required')
        if not all(isinstance(row[k],str) for k in ['solute_smiles','solvent1_smiles','solvent2_smiles','fraction_type']):
            raise ValueError('SMILES and fraction_type strings required')
        for k in ['temperature_K','fraction1','fraction2']:
            if isinstance(row[k],bool) or not isinstance(row[k],(int,float)) or not np.isfinite(row[k]):
                raise ValueError('finite numeric temperature/fractions required')
        info=structure(row['solute_smiles'])
        if not info or not 1<=info[3]<=256 or not 200<=row['temperature_K']<=500:
            raise ValueError('supported whole solute SMILES and 200..500K required')
        a,b,x,pure=composition(row['solvent1_smiles'],row['solvent2_smiles'],row['fraction1'],row['fraction2'],row['fraction_type'])
        if pure:
            raise ValueError('this candidate is trained only for binary mixtures,not pure endpoints')
        clean.append(dict(solute_smiles=info[0],solvent_a_smiles=a,solvent_b_smiles=b,solvent_a_mole_fraction=x,temperature_K=row['temperature_K']))
    f=pd.DataFrame(clean)
    columns=['solute_smiles','solvent_a_smiles','solvent_b_smiles']
    smiles=sorted(set().union(*(set(f[col]) for col in columns)))
    lookup={s:i for i,s in enumerate(smiles)}
    molecules=base.molecule_features(smiles)
    molecules[:,1024:]=np.clip((molecules[:,1024:]-np.array(state['descriptor_mean'],np.float32))/np.array(state['descriptor_scale'],np.float32),-10,10)
    part={col:np.array([lookup[s] for s in f[col]]) for col in columns}
    part['fraction']=f.solvent_a_mole_fraction.to_numpy(np.float32)
    t=f.temperature_K.to_numpy(np.float32)
    part['temperature']=np.column_stack([(t-300)/50,10*(300/t-1)]).astype(np.float32)
    return base.tensors(molecules,{'query':part},'cpu')


def manifest(bundle):
    root=Path(bundle).resolve()
    m=read_json(root/'manifest.json')
    if m['schema']!='minimol_mixture_bundle_v1' or m['seeds']!=[11,29]:
        raise ValueError('fixed two-seed mixture research bundle required')
    for name,digest in m['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('mixture bundle integrity mismatch')
    for name,digest in m['code_pins'].items():
        if sha256_file(code_file(name))!=digest:
            raise ValueError('mixture runtime code changed')
    return root,m


def predict(bundle,rows,single=False):
    root,m=manifest(bundle)
    state=read_json(root/'normalization.json')
    x,ds=encode(rows,state)
    series=[]
    for seed in ([11] if single else m['seeds']):
        model=MixtureNet()
        model.load_state_dict(torch.load(root/f'seed{seed}.pt',map_location='cpu',weights_only=True))
        series.append(model_predict(model,x,ds['query'],state))
    return [dict(log10_mole_fraction=float(v),mole_fraction=float(10.**v)) for v in np.mean(series,axis=0)]


def export(config,out):
    c=read_json(config)
    if c['schema']!='minimol_mixture_bundle_config_v1':
        raise ValueError('mixture bundle config required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('bundle dependency changed')
    screen=WORKSPACE/c['screen']
    r=read_json(screen/'report.json')
    for name,digest in r['files'].items():
        p=(screen/name).resolve()
        if not p.is_relative_to(screen.resolve()) or sha256_file(p)!=digest:
            raise ValueError('training artifact changed')
    if any(row['status']!='FIT_COMPLETE' for row in r['results']):
        raise ValueError('complete fits required')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    bundle=out/'bundle'
    bundle.mkdir()
    for name in ['seed11.pt','seed29.pt','normalization.json']:
        (bundle/name).write_bytes((screen/name).read_bytes())
    for source,dest in [('LICENSE-WEIGHTS','LICENSE'),('LICENSES/MixtureSolDB_Source_Review_v1.md','DATA_SOURCE_NOTICE.md')]:
        (bundle/dest).write_bytes((WORKSPACE/source).read_bytes())
    (bundle/'MODEL_CARD.md').write_text('''# MixtureSol research candidate

Measured log10solute molefraction in binary solvent mixtures. Shared molecule
encoder and symmetric solvent pooling;190785parameters per seed,381570total.
Two validation-selected checkpoints;no independent assessment. Per-record
verified stable solid phase is unavailable. The fixed development gate was
not passed;retain negative evidence and do not call this a release-quality win.

Inputs require both component SMILES,explicit fraction basis and fractions,
solute SMILES and Kelvin temperature. Mass fractions are converted with
component molar masses. Only binary mixtures,200..500K,whole molecules<=256atoms.
No generated experimental labels,no polymorph encoding or uncertainty guarantee.
Own tensors Apache2;dataCCBY4;seeLICENSE andDATA_SOURCE_NOTICE.md.
''')
    write_json(bundle/'manifest.json',dict(schema='minimol_mixture_bundle_v1',seeds=[11,29],
        parameters_single=r['parameters_single'],parameters_ensemble=r['parameters_ensemble'],
        quality_status='DEVELOPMENT_CANDIDATE' if r['development_gate'] else 'NEGATIVE_DEVELOPMENT_RESEARCH_CANDIDATE',
        stable_phase_verified=False,independent_assessment=False,weights_license='Apache-2.0',source_license='CC-BY-4.0',
        code_pins={k:v for k,v in c['pins'].items() if k.startswith('src/')},
        files={p.name:sha256_file(p) for p in bundle.iterdir()}))
    data=WORKSPACE/c['data']
    report=read_json(data/'report.json')
    p=data/'validation_inputs.parquet'
    if sha256_file(p)!=report['files'][p.name]:
        raise ValueError('replay input identity changed')
    inputs=pd.read_parquet(p).iloc[:32]
    query=[dict(solute_smiles=row.solute_smiles,solvent1_smiles=row.solvent_a_smiles,solvent2_smiles=row.solvent_b_smiles,
        fraction1=row.solvent_a_mole_fraction,fraction2=1-row.solvent_a_mole_fraction,fraction_type='mole',temperature_K=row.temperature_K)
        for row in inputs.itertuples()]
    actual=predict(bundle,query)
    expected=[]
    for seed in [11,29]:
        with np.load(screen/f'seed{seed}_validation.npz',allow_pickle=False) as archive:
            if not np.array_equal(archive['record_id'][:32],inputs.record_id.to_numpy(str)):
                raise ValueError('replay ordering mismatch')
            expected.append(archive['prediction'][:32])
    error=float(np.abs(np.array([p['log10_mole_fraction'] for p in actual])-np.mean(expected,axis=0)).max())
    if error>1e-5:
        raise ValueError('mixture native replay mismatch')
    write_json(out/'replay_fixture.json',dict(records=query,predictions=actual))
    result=dict(schema='minimol_mixture_bundle_export_v1',status='RESEARCH_BUNDLE_READY',native_replay_max_absolute_error=error,
        development_gate=r['development_gate'],holdout_inputs_read=False,holdout_labels_read=False,
        stable_phase_verified=False,independent_assessment=False,automatic_publication=False,
        files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    e=sub.add_parser('export')
    e.add_argument('config')
    e.add_argument('--out',required=True)
    infer=sub.add_parser('predict')
    infer.add_argument('bundle')
    infer.add_argument('--input',required=True)
    infer.add_argument('--out',required=True)
    infer.add_argument('--single',action='store_true')
    v=sub.add_parser('verify')
    v.add_argument('bundle')
    args=p.parse_args(argv)
    if args.operation=='export':
        export(args.config,args.out)
    elif args.operation=='verify':
        manifest(args.bundle)
    else:
        write_json(cache_destination(args.out,'artifacts'),predict(args.bundle,read_json(args.input),args.single))


if __name__=='__main__':
    main()
