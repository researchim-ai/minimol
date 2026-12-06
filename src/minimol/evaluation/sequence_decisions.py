"""Map raw activity distributions to typed DNA decisions."""
import math

import numpy as np


def probabilities(record, mu, scale, assays, temperature):
    if record.task=='raw_assay_choice':
        scores=mu/(float(np.mean(scale))*temperature)
        p=np.exp(scores-scores.max())
        values=dict(zip(assays,(p/p.sum()).tolist(),strict=True))
    else:
        assay=next((a for a in assays if record.task.endswith('_'+a)),None)
        if assay is None:
            raise ValueError('unknown raw-sequence task')
        index=assays.index(assay)
        def exceed(threshold):
            z=float((mu[index]-threshold)/(scale[index]*temperature))
            return 1/(1+math.exp(-max(-60,min(60,z))))
        if record.kind=='boolean':
            high=exceed(record.state['activity_threshold'])
            values={False:1-high,True:high}
        elif record.kind=='ordinal_score':
            low,high=exceed(0.),exceed(1.)
            values={'low':1-low,'medium':low-high,'high':high}
        else:
            raise ValueError('unsupported ordinal kind')
    result=[max(0.,float(values[o.value])) for o in record.options]
    return [p/sum(result) for p in result]

