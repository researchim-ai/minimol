"""Gold-free checks for independent question batching and threshold monotonicity."""
from __future__ import annotations

import copy
import math

from minimol.decision_lora import inference_request


def audit_semantics(records,predict,*,groups=32,delta=.5,tolerance=1e-6):
    if groups<1 or not math.isfinite(delta) or delta<=0 or tolerance<0:
        raise ValueError('invalid semantic audit settings')
    records=[r for r in records if r.split=='development']
    selected=list(dict.fromkeys(r.group_id for r in records))[:groups]
    batch_checks=[]
    monotonic=[]
    for group in selected:
        subset=[r for r in records if r.group_id==group]
        request=inference_request(subset).model_dump()
        combined=predict(request)['answers']
        if [v['question_id'] for v in combined]!=[q['question_id'] for q in request['questions']]:
            raise ValueError('batch output question identity/order mismatch')
        for question,answer in zip(request['questions'],combined,strict=True):
            single=predict({'state':request['state'],'questions':[question]})['answers'][0]
            if single['codes']!=answer['codes'] or len(single['probabilities'])!=len(answer['probabilities']):
                raise ValueError('candidate identity mismatch')
            difference=max(abs(a-b) for a,b in zip(single['probabilities'],answer['probabilities'],strict=True))
            batch_checks.append({'question_id':question['question_id'],'max_probability_difference':difference,
                                 'consistent':difference<=tolerance and type(single['value']) is type(answer['value']) and single['value']==answer['value']})
            if question['kind']!='boolean' or 'activity_threshold' not in question['question']:
                continue
            threshold=request['state'].get('activity_threshold')
            if not isinstance(threshold,(float,int)) or not math.isfinite(threshold):
                continue
            probabilities=[]
            true_code=next(o['code'] for o in question['options'] if o['value'] is True)
            for value in [threshold-delta,threshold+delta]:
                changed=copy.deepcopy(request['state'])
                changed['activity_threshold']=value
                output=predict({'state':changed,'questions':[question]})['answers'][0]
                probabilities.append(output['probabilities'][output['codes'].index(true_code)])
            monotonic.append({'question_id':question['question_id'],'p_lower_threshold':probabilities[0],
                              'p_higher_threshold':probabilities[1],
                              'monotone':probabilities[0]+tolerance>=probabilities[1]})
    if not selected:
        raise ValueError('no development groups for semantic audit')
    return {'groups':len(selected),'batch_checks':batch_checks,'threshold_checks':monotonic,
            'batch_equivalence_rate':sum(v['consistent'] for v in batch_checks)/len(batch_checks),
            'threshold_monotonicity_rate':sum(v['monotone'] for v in monotonic)/len(monotonic) if monotonic else None,
            'scope':'gold-free semantic consistency only; not a correctness or risk guarantee'}
