import math

from minimol.decision_lora import generate_policy_benchmark, load_records
from minimol.evaluation.decision_semantics import audit_semantics


def predictor(request,reverse=False):
    answers=[]
    for q in request['questions']:
        if q['kind']=='boolean':
            probability=1/(1+math.exp(request['state']['activity_threshold']*(-1 if reverse else 1)))
            p=[probability if o['value'] is True else 1-probability for o in q['options']]
        else:
            p=[1/len(q['options'])]*len(q['options'])
        chosen=max(range(len(p)),key=p.__getitem__)
        answers.append({'question_id':q['question_id'],'codes':[o['code'] for o in q['options']],
                        'probabilities':p,'value':q['options'][chosen]['value']})
    return {'answers':answers}


def test_batching_and_threshold_checks_are_gold_free(tmp_path):
    p=tmp_path/'data.jsonl'
    generate_policy_benchmark(p,40)
    records=load_records(p)
    good=audit_semantics(records,predictor,groups=4)
    assert good['batch_equivalence_rate']==1
    assert good['threshold_monotonicity_rate']==1
    bad=audit_semantics(records,lambda request:predictor(request,reverse=True),groups=4)
    assert bad['threshold_monotonicity_rate']==0
