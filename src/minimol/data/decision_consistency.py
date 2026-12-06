"""Train-only answer-code and threshold counterfactual augmentation.

Known P/E measurements permit exact counterfactual labels. Raw unknown targets do not.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from minimol.decision_lora import DecisionRecord, canonical, fingerprint, load_records


def augment_consistency(data,out,*,delta=.05,max_new_records=20000):
    import math

    if not math.isfinite(delta) or delta<=0 or max_new_records<1:
        raise ValueError('positive finite augmentation settings required')
    out=Path(out)
    if out.exists():
        raise ValueError('new augmentation output directory required')
    records=load_records(data,required_splits=('train','development','calibration'))
    if any(r.split=='test' for r in records):
        raise ValueError('do not open closed-test labels for augmentation')
    seen=set()
    additions=[]
    pairs=[]
    skipped=Counter()
    for original in records:
        if original.split!='train':
            continue
        key=canonical([original.track,original.task,original.group_id,original.state,original.question])
        if key in seen:
            continue
        seen.add(key)
        gold=next(o.value for o in original.options if o.code==original.answer)
        for name in ['reverse_options','rotate_codes']:
            item=original.model_dump()
            item['id']+=':consistency_'+name
            item['options']=copy.deepcopy(item['options'])
            codes=[o['code'] for o in item['options']]
            if name=='reverse_options':
                item['options'].reverse()
            else:
                for i,option in enumerate(item['options']):
                    option['code']=codes[(i+1)%len(codes)]
            item['answer']=next(o['code'] for o in item['options'] if type(o['value']) is type(gold) and o['value']==gold)
            item['case_tags']+=['train_consistency_'+name]
            additions.append(DecisionRecord.model_validate(item))
        if original.kind!='boolean':
            continue
        if original.source=='minimol_policy_v1' and original.task=='threshold_boolean':
            value=original.state['candidates'][0]['activity']/original.state['activity_scale']
        elif original.source=='local_malinois_measured_summaries' and original.task=='measured_threshold_boolean':
            value=next(o['activity_log2fc'] for o in original.state['observations'] if o['assay']=='K562')
        else:
            skipped[original.source+'/'+original.task]+=1
            continue
        pair=[]
        for name,threshold in [('below',value-delta),('above',value+delta)]:
            item=original.model_dump()
            item['id']+=':consistency_threshold_'+name
            item['state']=copy.deepcopy(item['state'])
            item['state']['activity_threshold']=threshold
            item['answer']=next(o['code'] for o in item['options'] if o['value'] is (value>threshold))
            item['case_tags']+=['train_threshold_counterfactual']
            record=DecisionRecord.model_validate(item)
            additions.append(record)
            pair.append(record.id)
        pairs.append({'group_id':original.group_id,'task':original.task,'lower_threshold_id':pair[0],
                      'higher_threshold_id':pair[1],'constraint':'P(true | lower threshold) >= P(true | higher threshold)'})
    if len(additions)>max_new_records:
        raise ValueError('augmentation exceeds explicit record budget; choose a smaller source or explicit new cap')
    out.mkdir(parents=True)
    target=out/'train_dev_cal.jsonl'
    original_bytes=Path(data).read_bytes()
    target.write_bytes(original_bytes+(b'' if original_bytes.endswith(b'\n') else b'\n')+
                       ''.join(canonical(r.model_dump())+'\n' for r in additions).encode())
    load_records(target,required_splits=('train','development','calibration'))
    old_eval=[canonical(r.model_dump()) for r in records if r.split!='train']
    new_eval=[canonical(r.model_dump()) for r in load_records(target) if r.split!='train']
    if old_eval!=new_eval:
        raise AssertionError('evaluation changed during train-only augmentation')
    (out/'monotonic_pairs.jsonl').write_text(''.join(canonical(p)+'\n' for p in pairs))
    manifest={'source_sha256':fingerprint(data),'artifact_sha256':fingerprint(target),
              'added_train_records':len(additions),'monotonic_pairs':len(pairs),'delta':delta,
              'unchanged_evaluation_sha256':hashlib.sha256(canonical(old_eval).encode()).hexdigest(),
              'skipped_unknown_threshold_targets':dict(skipped),'independent_new_measurements':0,
              'license_statuses':sorted({r.license_status for r in records}),
              'scope':'exact known-evidence train counterfactuals; no test changes and no claim of hard model invariance'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--delta',type=float,default=.05)
    p.add_argument('--max-new-records',type=int,default=20000)
    print(json.dumps(augment_consistency(**vars(p.parse_args())),indent=2))


if __name__=='__main__':
    main()
