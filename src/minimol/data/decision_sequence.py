"""Raw DNA decision benchmark: unknown targets are never supplied in state."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from minimol.data.inner_split import load_inner_split
from minimol.decision_lora import DecisionRecord, Option, canonical, fingerprint, load_records

ASSAYS=('K562','HepG2','SK-N-SH')


def build_sequence(data, split, out, *, train_groups=2000, development_groups=128, calibration_groups=128, seed=11):
    out=Path(out)
    if out.exists():
        raise ValueError('sequence benchmark output must be a new directory')
    manifest,assignments=load_inner_split(Path(split))
    if manifest['version']!='malinois_inner_v2' or manifest['data_sha256']!=fingerprint(data):
        raise ValueError('matching interval/RC-aware inner_v2 assignments are required')
    if assignments.groupby('locus_group').partition.nunique().max()>1:
        raise ValueError('components cross partitions; audited block units are required')
    frame=pd.read_parquet(data,columns=['sequence_hash','sequence','assay','y_log2fc','valid_y'],filters=[('split','==','train')])
    frame=frame.loc[frame.valid_y & frame.y_log2fc.notna()]
    values=frame.pivot_table(index='sequence_hash',columns='assay',values='y_log2fc',aggfunc='mean').reindex(columns=ASSAYS).dropna()
    sequences=frame.drop_duplicates('sequence_hash').set_index('sequence_hash').sequence
    joined=assignments.merge(values.reset_index(),on='sequence_hash',validate='one_to_one')
    budgets={'inner_train':train_groups,'development':development_groups,'calibration':calibration_groups}
    selected={}
    for name,count in budgets.items():
        groups=sorted(joined.loc[joined.partition==name,'locus_group'].unique())[:count]
        if count<1 or len(groups)!=count:
            raise ValueError('insufficient independent groups for requested split')
        selected[name]=set(groups)
    rng=random.Random(seed)
    records=[]
    for _,row in joined.sort_values('sequence_hash').drop_duplicates('locus_group').iterrows():
        partition=row['partition']
        if partition not in selected or row['locus_group'] not in selected[partition]:
            continue
        sequence_id=str(row['sequence_hash'])
        sequence=str(sequences.at[sequence_id]).upper()
        if not 73<=len(sequence)<=200 or set(sequence)-set('ACGTN'):
            raise ValueError('unsupported DNA domain in selected raw-sequence state')
        state={'sequence':sequence,'assays':list(ASSAYS),'activity_threshold':.75,
               'evidence_kind':'raw DNA only; no supplied measurements or forecasts'}
        tasks=[('raw_assay_choice','choice',
                'Predict which assay will have the largest MPRA activity_log2fc for this DNA. Measurements are not provided.',
                list(ASSAYS),max(ASSAYS,key=lambda a:row[a]),None)]
        for assay in ASSAYS:
            observed=float(row[assay])
            tasks.extend([
                ('raw_threshold_'+assay,'boolean',f'Predict whether MPRA activity_log2fc in {assay} will be strictly above activity_threshold for this DNA.',
                 [False,True],observed>.75,None),
                ('raw_ordinal_'+assay,'ordinal_score',f'Predict MPRA activity_log2fc in {assay}: low below 0, medium from 0 inclusive to 1 exclusive, high from 1 inclusive.',
                 ['low','medium','high'],'low' if observed<0 else 'medium' if observed<1 else 'high',['low','medium','high'])])
        for task,kind,question,values,gold,bins in tasks:
            rng.shuffle(values)
            options=[Option(code=chr(65+j),value=value,description=str(value)) for j,value in enumerate(values)]
            answer=next(o.code for o in options if type(o.value) is type(gold) and o.value==gold)
            records.append(DecisionRecord(id=f'raw:{sequence_id}:{task}',group_id='mpra:'+str(row['locus_group']),
                entity_ids=['mpra:'+sequence_id],split='train' if partition=='inner_train' else partition,
                task=task,kind=kind,track='sequence_prediction',source='local_malinois_raw_sequence_v1',
                license_status='LOCAL_USE',schema_version='minimol.decision.v1',units='log2 fold change',
                state=state,question=question,options=options,ordinal_bins=bins,answer=answer,
                template_family='raw_sequence_v1',case_tags=['unknown_activity_target']))
    out.mkdir(parents=True)
    path=out/'train_dev_cal.jsonl'
    path.write_text(''.join(canonical(r.model_dump())+'\n' for r in records))
    load_records(path,required_splits=('train','development','calibration'))
    report={'version':'minimol_raw_sequence_v1','source_sha256':fingerprint(data),
            'assignments_sha256':manifest['assignments_sha256'],'artifact_sha256':fingerprint(path),
            'counts':dict(Counter(r.split for r in records)),
            'group_counts':{name:len(groups) for name,groups in selected.items()},
            'assays':list(ASSAYS),'threshold':.75,'ordinal_boundaries':[0,1],
            'license_status':'LOCAL_USE','test_used':False,
            'scope':'Raw DNA prediction. Development was used for model selection; not a final independent benchmark.',
            'coordinate_assumption':manifest['interval_assumption'],'template_holdout':False,
            'builder_sha256':fingerprint(__file__)}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--train-groups',type=int,default=2000)
    p.add_argument('--development-groups',type=int,default=128)
    p.add_argument('--calibration-groups',type=int,default=128)
    p.add_argument('--seed',type=int,default=11)
    print(json.dumps(build_sequence(**vars(p.parse_args())),indent=2))


if __name__=='__main__':
    main()
