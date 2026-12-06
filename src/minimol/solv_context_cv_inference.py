"""Fixed-epoch full-TRAIN refit and portable inference for the CV-selected candidate."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_bigsol_data import load
from minimol.research_solv_context_cv import CURVE, Model, sample_indices
from minimol.runtime import code_file
from minimol.solv_context_runtime import encode
from minimol.tracking import sha256_file


def bundle_manifest(root):
    root=Path(root).resolve()
    m=read_json(root/'manifest.json')
    if m['schema']!='minimol_solv_context_cv_bundle_v1' or m['seeds']!=[11,29] or m['recipe']!='pair_curve':
        raise ValueError('fixed two-seed CV candidate required')
    for name,digest in m['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('candidate bundle changed')
    for name,digest in m['code_pins'].items():
        if sha256_file(code_file(name))!=digest:
            raise ValueError('candidate runtime changed')
    return root,m


def predict(bundle, rows, single=False):
    root,m=bundle_manifest(bundle)
    state=read_json(root/'normalization.json')
    molecules,part=encode(rows,state)
    x,ds=base.tensors(molecules,{'query':part},'cpu')
    predictions=[]
    for seed in ([11] if single else m['seeds']):
        model=Model(m['recipe'])
        model.load_state_dict(torch.load(root/f'seed{seed}.pt',map_location='cpu',weights_only=True))
        predictions.append(base.predict(model,x,ds['query'],state))
    values=np.mean(predictions,axis=0)
    return [dict(log10_mole_fraction=float(v),mole_fraction=float(10.**v)) for v in values]


def refit(config,out,device='cpu'):
    c=read_json(config)
    if c['schema']!='minimol_solv_context_cv_refit_protocol_v1' or c['seeds']!=[11,29]:
        raise ValueError('fixed two-seed refit required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('refit dependency changed')
    root=WORKSPACE/c['cv']
    cv=read_json(root/'report.json')
    verification=read_json(WORKSPACE/c['verification'])
    if cv['selected']!='pair_curve' or verification['status']!='PASS' or verification['source_report_sha256']!=sha256_file(root/'report.json'):
        raise ValueError('verified robust development selection required')
    epochs={str(seed):int(np.median([read_json(root/f'fold{fold}/pair_curve_seed{seed}.json')['best_epoch'] for fold in range(3)])) for seed in c['seeds']}
    if epochs!=c['epochs'] or any(e<1 or e>160 for e in epochs.values()):
        raise ValueError('epochs must be median calibration-selected CV epochs,never test-selected')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _,parts=load(c['data'],('train',))
    frame=parts['train']
    molecules,inputs,state=base.representation(parts)
    x,ds=base.tensors(molecules,inputs,device)
    y=torch.from_numpy(((frame.value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    curves=list(frame.groupby(CURVE,sort=True,dropna=False).indices.values())
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    bundle=out/'bundle'
    bundle.mkdir()
    write_json(bundle/'normalization.json',state)
    rows=[]
    smoke=[]
    for seed in c['seeds']:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=Model('pair_curve').to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        start=time.monotonic()
        steps=0
        for _ in range(epochs[str(seed)]):
            model.train()
            ids=sample_indices(curves,len(frame),'pair_curve',rng)
            for offset in range(0,len(ids),1024):
                if time.monotonic()-start>=90:
                    raise ValueError('refit time cap:incomplete model must not be used')
                indices=torch.from_numpy(ids[offset:offset+1024]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.l1_loss(base.forward(model,x,ds['train'],indices),y[indices])
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite refit loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                steps+=1
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},bundle/f'seed{seed}.pt')
        # TRAIN-only replay fixtures are ignored artifacts,not part of the inference bundle.
        tiny={k:v[:32] for k,v in ds['train'].items()}
        smoke.append(base.predict(model,x,tiny,state))
        rows.append(dict(seed=seed,epochs=epochs[str(seed)],optimizer_steps=steps,parameters=sum(p.numel() for p in model.parameters()),fit_seconds=time.monotonic()-start))
    for source,dest in [('LICENSE-WEIGHTS','LICENSE'),('LICENSES/BigSolDB22_Source_Review_v1.md','DATA_SOURCE_NOTICE.md')]:
        (bundle/dest).write_bytes((WORKSPACE/source).read_bytes())
    (bundle/'MODEL_CARD.md').write_text('''# Solv-Context CV research candidate

Two shared solute/solvent fingerprint networks:215170parameters each,430340total.
Inputs:whole soluteSMILES,whole solventSMILES,200..500Kelvin. Stable equilibrium
phase assumed;polymorph identity not encoded. Output:log10reportedmolefraction,
not molar logS. Ensemble averages clipped log predictions,not molefractions.

Three-family-fold TRAIN-only development:meanfoldMAE0.654954 vs matched
ExtraTrees0.687015 (4.67%point improvement),pooledMAE0.646203 vs0.691327.
One fold was0.65%worse. Different seeds have different quality. Selection used
the fixed seed11/29mean. This full-TRAIN refit has no new independent assessment.
Earlier consumed holdout rejected the previous candidate;its negative result
is preserved. This CV result does not overturn that test or establish SOTA.

Source BigSolDB2.2 record22648301,CCBY4;seeDATA_SOURCE_NOTICE.md for citation and
transforms. Own tensors Apache2;seeLICENSE. Noauthor endorsement implied.
No experimental validity,uncertainty,clinical or universal quality guarantee.
''')
    manifest=dict(schema='minimol_solv_context_cv_bundle_v1',recipe='pair_curve',seeds=[11,29],
        parameters_single=215170,parameters_ensemble=430340,weights_license='Apache-2.0',
        source_license='CC-BY-4.0',independent_assessment=False,quality_status='TRAIN_ONLY_CV_SELECTED_RESEARCH_CANDIDATE',
        code_pins={k:v for k,v in c['pins'].items() if k.startswith('src/')},
        epochs=epochs,files={p.name:sha256_file(p) for p in bundle.iterdir()})
    write_json(bundle/'manifest.json',manifest)
    query=frame[['solute_smiles','solvent_smiles','temperature_K']].iloc[:32].to_dict('records')
    reloaded=np.array([p['log10_mole_fraction'] for p in predict(bundle,query)])
    error=float(np.abs(reloaded-np.mean(smoke,axis=0)).max())
    if error>1e-5:
        raise ValueError('native CPU replay mismatch')
    write_json(out/'replay_fixture.json',dict(records=query,predictions=reloaded.tolist()))
    result=dict(schema='minimol_solv_context_cv_refit_v1',status='RESEARCH_CANDIDATE_READY',fits=rows,
        rows=len(frame),curves=len(curves),epochs_selection='median of calibration-selected epochs per seed across CV folds',
        outer_validation_read=False,old_holdout_read=False,new_independent_assessment=False,
        native_replay_max_absolute_error=error,automatic_publication=False,
        files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    train=sub.add_parser('refit')
    train.add_argument('config')
    train.add_argument('--out',required=True)
    train.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    infer=sub.add_parser('predict')
    infer.add_argument('bundle')
    infer.add_argument('--input',required=True)
    infer.add_argument('--out',required=True)
    infer.add_argument('--single',action='store_true')
    args=parser.parse_args(argv)
    if args.operation=='refit':
        refit(args.config,args.out,args.device)
    else:
        rows=predict(args.bundle,read_json(args.input),args.single)
        write_json(cache_destination(args.out,'artifacts'),rows)


if __name__=='__main__':
    main()
