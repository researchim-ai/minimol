"""Group-balanced semantic train priors, independent of answer-code assignments."""
from __future__ import annotations

from collections import Counter, defaultdict

from minimol.decision_lora import canonical


def value_key(value):
    return canonical({'type':type(value).__name__,'value':value})


def prior_predictions(train,records,*,smoothing=.5):
    if not train or any(r.split!='train' for r in train) or smoothing<=0:
        raise ValueError('positive smoothing and train-only prior fitting are required')
    grouped=defaultdict(dict)
    for r in train:
        gold=next(o.value for o in r.options if o.code==r.answer)
        grouped[(r.track+'/'+r.task,r.group_id)][(canonical(r.state),value_key(gold))]=gold
    counts=defaultdict(Counter)
    for (task,_),queries in grouped.items():
        for value in queries.values():
            counts[task][value_key(value)]+=1/len(queries)
    predictions=[]
    cold=set()
    for r in records:
        key=r.track+'/'+r.task
        if key not in counts:
            cold.add(key)
        weights=[counts[key][value_key(o.value)]+smoothing for o in r.options]
        predictions.append({'id':r.id,'codes':[o.code for o in r.options],
                            'probabilities':[v/sum(weights) for v in weights]})
    return predictions,{'smoothing':smoothing,'group_balanced':True,'cold_tasks_uniform':sorted(cold)}
