"""Descriptive TRAIN-only OOF error slices and exact sampler-exposure reconstruction."""

import argparse

import numpy as np
import pandas as pd

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_mixture_cv import RECIPES, grouping, sample, score
from minimol.research_mixture_data import load
from minimol.research_solv_context_cv import split
from minimol.tracking import sha256_file


def exposure(frame,recipe,seed,epochs):
    curves,families=grouping(frame)
    rng=np.random.default_rng(seed)
    counts=np.zeros(len(frame),dtype=np.int64)
    for _ in range(epochs):
        np.add.at(counts,sample(curves,families,len(frame),recipe,rng),1)
    return dict(epochs=epochs,total_sample_draws=int(counts.sum()),distinct_rows=int((counts>0).sum()),
        fit_rows=len(frame),row_coverage=float((counts>0).mean()),unseen_fit_rows=int((counts==0).sum()),
        curves_observed=sum(bool(counts[rows].sum()) for rows in curves),curves_total=len(curves))


def support(train,evaluation):
    keys=['solvent_a_smiles','solvent_b_smiles']
    ranges=train.groupby(keys).agg(xmin=('solvent_a_mole_fraction','min'),xmax=('solvent_a_mole_fraction','max'),
        tmin=('temperature_K','min'),tmax=('temperature_K','max'))
    table=evaluation[keys+['solvent_a_mole_fraction','temperature_K','publication_id','input_fraction_type']].merge(ranges,on=keys,how='left',validate='m:1')
    seen=table.xmin.notna()
    x,t=table.solvent_a_mole_fraction,table.temperature_K
    return pd.DataFrame(dict(solvent_pair=np.where(seen,'seen_pair','unseen_pair'),
        composition_support=np.where(~seen,'unseen_pair',np.where((x>=table.xmin)&(x<=table.xmax),'within_fit_range','outside_fit_range')),
        temperature_support=np.where(~seen,'unseen_pair',np.where((t>=table.tmin)&(t<=table.tmax),'within_fit_range','outside_fit_range')),
        publication=np.where(table.publication_id.isin(set(train.publication_id)),'shared_publication','new_publication'),
        original_fraction_basis=table.input_fraction_type.to_numpy()))


def diagnose(config,out):
    c=read_json(config)
    if c['schema']!='minimol_mixture_cv_diagnostics_protocol_v1':
        raise ValueError('frozen diagnostic protocol required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('diagnostic dependency changed')
    root=(WORKSPACE/c['cv']).resolve()
    if not root.is_relative_to((WORKSPACE/'artifacts').resolve()):
        raise ValueError('local CV evidence required')
    verification=read_json(WORKSPACE/c['verification'])
    if verification['status']!='PASS' or verification['source_report_sha256']!=sha256_file(root/'report.json'):
        raise ValueError('verified CV required before interpreting errors')
    cv=read_json(root/'protocol.json')
    _,parts=load(cv['data'],('train',))
    frame=parts['train']
    assignment=pd.read_parquet(WORKSPACE/cv['folds'])
    foldids=assignment.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    with np.load(root/'out_of_fold_predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['record_id'],frame.record_id.to_numpy(str)) or not np.array_equal(archive['fold'],foldids):
            raise ValueError('OOF alignment changed')
        pred={'control':archive['control'].copy()}
        pred.update({name:np.mean([archive[f'{name}_seed{seed}'] for seed in [11,29]],axis=0) for name in RECIPES})
    annotations=pd.DataFrame(index=range(len(frame)),columns=['solvent_pair','composition_support','temperature_support','publication','original_fraction_basis'])
    exposures=[]
    for fold in range(3):
        nested=split(frame,assignment,fold)
        covariates=support(nested['train'],nested['evaluation'])
        annotations.loc[foldids==fold,:]=covariates.to_numpy()
        for name in RECIPES:
            for seed in [11,29]:
                fit=read_json(root/f'fold{fold}/{name}_seed{seed}.json')
                row=exposure(nested['train'],name,seed,fit['best_epoch'])
                exposures.append(dict(fold=fold,recipe=name,seed=seed,**row))
    slices={}
    for column in annotations:
        slices[column]={}
        for value in sorted(annotations[column].unique()):
            mask=annotations[column].to_numpy()==value
            slices[column][value]=dict(rows=int(mask.sum()),families=frame.loc[mask].family_id.nunique(),
                metrics={name:score(frame.loc[mask],values[mask]) for name,values in pred.items()})
    report=dict(schema='minimol_mixture_cv_diagnostics_v1',status='DESCRIPTIVE_DEVELOPMENT_DIAGNOSTICS_COMPLETE',
        rows=len(frame),support_slices=slices,checkpoint_exposure=exposures,
        exposure_note='Exact NumPy sampler replay up to chosen epoch;draw counts are not biological measurements or causal evidence.',
        outer_validation_read=False,holdout_inputs_read=False,holdout_labels_read=False,
        new_model_fits=0,model_selection_changed=False,independent_quality_claim=False,automatic_publication=False,
        interpretation='Post-development descriptive slices,not causal explanations,independent tests or authorization to widen HPO.')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',c)
    write_json(out/'report.json',report)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    diagnose(args.config,args.out)


if __name__=='__main__':
    main()
