"""Portable 6785-parameter measured-mixture candidate; descriptor-only native inference."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from torch import nn

from minimol import research_mixture_baseline as features
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.mixture_inference import KEYS
from minimol.research_b3db_data import structure
from minimol.research_mixture_audit import composition
from minimol.research_mixture_data import load
from minimol.research_mixture_descriptor import DescriptorNet, normalize
from minimol.research_mixture_descriptor import predict as model_predict
from minimol.runtime import code_file
from minimol.tracking import sha256_file


def molecule_descriptors(smiles):
    out=np.zeros((len(smiles),8),np.float32)
    for i,s in enumerate(smiles):
        mol=Chem.MolFromSmiles(s)
        if mol is None or not 1<=mol.GetNumAtoms()<=256:
            raise ValueError('supported whole molecule required')
        out[i]=[Descriptors.MolWt(mol),Crippen.MolLogP(mol),rdMolDescriptors.CalcTPSA(mol),
            Lipinski.NumHDonors(mol),Lipinski.NumHAcceptors(mol),Lipinski.NumRotatableBonds(mol),
            rdMolDescriptors.CalcNumRings(mol),rdMolDescriptors.CalcFractionCSP3(mol)]
    if not np.isfinite(out).all():
        raise ValueError('finite descriptors required')
    return out


def encode(rows,state):
    if not isinstance(rows,list) or not rows:
        raise ValueError('nonempty list required')
    clean=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)!=KEYS:
            raise ValueError('exact mixture fields required')
        if not all(isinstance(row[k],str) for k in ['solute_smiles','solvent1_smiles','solvent2_smiles','fraction_type']):
            raise ValueError('SMILES/fraction_type strings required')
        for k in ['fraction1','fraction2','temperature_K']:
            if isinstance(row[k],bool) or not isinstance(row[k],(int,float)) or not np.isfinite(row[k]):
                raise ValueError('finite numeric fractions and temperature required')
        info=structure(row['solute_smiles'])
        if not info or not 1<=info[3]<=256 or not 200<=row['temperature_K']<=500:
            raise ValueError('whole SMILES<=256atoms and 200..500K required')
        a,b,x,pure=composition(row['solvent1_smiles'],row['solvent2_smiles'],row['fraction1'],row['fraction2'],row['fraction_type'])
        if pure:
            raise ValueError('binary mixtures only;pure endpoints excluded')
        clean.append((info[0],a,b,x,row['temperature_K']))
    smiles=sorted({s for row in clean for s in row[:3]})
    lookup={s:i for i,s in enumerate(smiles)}
    values=molecule_descriptors(smiles)
    values=np.clip((values-np.array(state['descriptor_mean'],np.float32))/np.array(state['descriptor_scale'],np.float32),-10,10)
    s,a,b=[values[[lookup[row[i]] for row in clean]] for i in range(3)]
    x=np.array([row[3] for row in clean],np.float32)[:,None]
    t=np.array([row[4] for row in clean],np.float32)
    mixed=x*a+(1-x)*b
    contrast=x*(1-x)*(a-b)**2
    raw=np.concatenate([s,mixed,s*mixed,contrast,x*(1-x),np.column_stack([(t-300)/50,10*(300/t-1)])],axis=1).astype(np.float32)
    result=(raw-np.array(state['feature_mean'],np.float32))/np.array(state['feature_scale'],np.float32)
    if not np.isfinite(result).all():
        raise ValueError('finite normalized inputs required')
    return torch.from_numpy(result.astype(np.float32))


def manifest(bundle):
    root=Path(bundle).resolve()
    m=read_json(root/'manifest.json')
    if m['schema']!='minimol_mixture_descriptor_bundle_v1' or m['seeds']!=[11,29] or m['recipe']!='descriptor_mlp':
        raise ValueError('fixed tiny descriptor candidate required')
    for name,digest in m['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=digest:
            raise ValueError('descriptor bundle changed')
    for name,digest in m['code_pins'].items():
        if sha256_file(code_file(name))!=digest:
            raise ValueError('descriptor runtime changed')
    return root,m


def predict(bundle,rows,single=False):
    root,m=manifest(bundle)
    state=read_json(root/'normalization.json')
    x=encode(rows,state)
    values=[]
    for seed in ([11] if single else m['seeds']):
        model=DescriptorNet('descriptor_mlp')
        model.load_state_dict(torch.load(root/f'seed{seed}.pt',map_location='cpu',weights_only=True))
        values.append(model_predict(model,x,state))
    return [dict(log10_mole_fraction=float(v),mole_fraction=float(10.**v)) for v in np.mean(values,axis=0)]


def refit(config,out,device='cpu'):
    c=read_json(config)
    if c['schema']!='minimol_mixture_descriptor_refit_protocol_v1' or c['scope']!='research_export_no_quality_promotion':
        raise ValueError('explicit research-only tiny refit required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('refit dependency changed')
    cv=WORKSPACE/c['cv']
    r=read_json(cv/'report.json')
    v=read_json(WORKSPACE/c['verification'])
    if v['status']!='PASS' or v['source_report_sha256']!=sha256_file(cv/'report.json'):
        raise ValueError('verified descriptor development required')
    epochs={str(seed):int(np.median([read_json(cv/f'fold{f}/descriptor_mlp_seed{seed}.json')['best_epoch'] for f in range(3)])) for seed in [11,29]}
    if epochs!=c['epochs'] or any(e<1 or e>160 for e in epochs.values()):
        raise ValueError('fixed median calibration epochs required')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _,parts=load(c['data'],('train',))
    frame=parts['train']
    raw,state=features.representation(parts)
    y=frame.value.to_numpy(float)
    state.update(target_mean=float(y.mean()),target_scale=max(float(y.std()),1e-6))
    matrices,state=normalize(raw,state)
    x=torch.from_numpy(matrices['train']).to(device)
    y=torch.from_numpy(((y-state['target_mean'])/state['target_scale']).astype(np.float32)).to(device)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    bundle=out/'bundle'
    bundle.mkdir()
    write_json(bundle/'normalization.json',state)
    rows,smoke=[],[]
    for seed in [11,29]:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=DescriptorNet('descriptor_mlp').to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        start=time.monotonic()
        steps=0
        for _ in range(epochs[str(seed)]):
            model.train()
            permutation=rng.permutation(len(y))
            for offset in range(0,len(y),1024):
                if time.monotonic()-start>=90:
                    raise ValueError('incomplete refit exceeded budget')
                ids=torch.from_numpy(permutation[offset:offset+1024]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.l1_loss(model(x[ids]),y[ids])
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite refit loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                steps+=1
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},bundle/f'seed{seed}.pt')
        smoke.append(model_predict(model,x[:32],state))
        rows.append(dict(seed=seed,epochs=epochs[str(seed)],optimizer_steps=steps,trainable_parameters=6785,fit_seconds=time.monotonic()-start))
    for source,dest in [('LICENSE-WEIGHTS','LICENSE'),('LICENSES/MixtureSolDB_Source_Review_v1.md','DATA_SOURCE_NOTICE.md')]:
        (bundle/dest).write_bytes((WORKSPACE/source).read_bytes())
    metrics=r['results']['descriptor_mlp']
    gate=bool(metrics['robustness_gate'] and r['all_fits_eligible'])
    (bundle/'MODEL_CARD.md').write_text(f'''# MixtureSol descriptor research candidate

6785fitted neural parameters/seed,13570fixedtwo-seed ensemble. Each tensorfile
also stores36fixedzero linear-buffer scalars,not learned Ridge coefficients.
Descriptor-only inference builds no Morgan fingerprints. Inputs:solute andtwo
solvents,explicitmass/molefractions,Kelvin;binarymixtures,200..500K,wholeSMILES
<=256atoms. Outputlog10reportedsolute molefraction,notg/100g or molarlogS.
Stable solid phase is not established by this source;polymorphs not encoded.

TRAIN-onlynestedfamilyCVensemblemeanfoldMAE{metrics['mean_fold_mae']:.6f}
vs{r['primary_control']} {r['control']['mean_fold_mae']:.6f};familymacro
{metrics['pooled']['family_macro_mae']:.6f}vs{r['control']['pooled']['family_macro_mae']:.6f}.
Robustnessgate passed:{gate}. Per-fold results remain in the pinned CV report.
Earlier190785parameter fingerprint networks were worse in separate development
runs with different recipes;this comparison does not isolate representation
causality. FullTRAINrefit has NO new independent assessment and is not promoted
as a quality release. Holdout45119not modelscored. No uncertainty guarantee.

Own tensors Apache2;dataCCBY4;seeLICENSE andDATA_SOURCE_NOTICE.md for attribution
and transforms. No author endorsement,no automatic publication.
''')
    m=dict(schema='minimol_mixture_descriptor_bundle_v1',recipe='descriptor_mlp',seeds=[11,29],epochs=epochs,
        fitted_parameters_single=6785,fitted_parameters_ensemble=13570,stored_tensor_scalars_per_seed=6821,
        quality_status='RESEARCH_ONLY_NO_INDEPENDENT_ASSESSMENT',development_gate=gate,
        independent_assessment=False,stable_phase_verified=False,weights_license='Apache-2.0',source_license='CC-BY-4.0',
        code_pins={k:v for k,v in c['pins'].items() if k.startswith('src/')},files={p.name:sha256_file(p) for p in bundle.iterdir()})
    write_json(bundle/'manifest.json',m)
    query=[dict(solute_smiles=row.solute_smiles,solvent1_smiles=row.solvent_a_smiles,solvent2_smiles=row.solvent_b_smiles,
        fraction1=row.solvent_a_mole_fraction,fraction2=1-row.solvent_a_mole_fraction,fraction_type='mole',temperature_K=row.temperature_K)
        for row in frame.iloc[:32].itertuples()]
    actual=predict(bundle,query)
    error=float(np.abs(np.array([p['log10_mole_fraction'] for p in actual])-np.mean(smoke,axis=0)).max())
    if error>1e-5:
        raise ValueError('descriptor native feature/weight replay mismatch')
    write_json(out/'replay_fixture.json',dict(records=query,predictions=actual))
    result=dict(schema='minimol_mixture_descriptor_refit_v1',status='RESEARCH_CANDIDATE_READY',fits=rows,rows=len(frame),
        native_replay_max_absolute_error=error,source_development_selected=r['selected'],quality_promotion=False,
        outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,independent_assessment=False,
        fingerprints_computed_at_inference=False,automatic_publication=False,
        files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    r=sub.add_parser('refit')
    r.add_argument('config')
    r.add_argument('--out',required=True)
    r.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    i=sub.add_parser('predict')
    i.add_argument('bundle')
    i.add_argument('--input',required=True)
    i.add_argument('--out',required=True)
    i.add_argument('--single',action='store_true')
    v=sub.add_parser('verify')
    v.add_argument('bundle')
    args=p.parse_args(argv)
    if args.operation=='refit':
        refit(args.config,args.out,args.device)
    elif args.operation=='verify':
        manifest(args.bundle)
    else:
        write_json(cache_destination(args.out,'artifacts'),predict(args.bundle,read_json(args.input),args.single))


if __name__=='__main__':
    main()
