import pytest

from minimol.decision_lora import generate_policy_benchmark, load_records
from minimol.evaluation.decision_errors import diagnose
from minimol.evaluation.decision_priors import prior_predictions


def test_semantic_priors_ignore_code_augmentation_and_use_train_only(tmp_path):
    p=tmp_path/'data.jsonl'
    generate_policy_benchmark(p,40)
    rows=load_records(p)
    train=[r for r in rows if r.split=='train']
    evaluation=[r for r in rows if r.split=='development']
    original,meta=prior_predictions(train,evaluation)
    duplicated,_=prior_predictions(train+train,evaluation)
    assert original==duplicated
    assert meta['group_balanced'] is True
    with pytest.raises(ValueError,match='train-only'):
        prior_predictions(rows,evaluation)
    first=evaluation[0]
    reordered=first.model_copy(update={'options':list(reversed(first.options))})
    permuted,_=prior_predictions(train,[reordered])
    assert permuted[0]['probabilities']==list(reversed(original[0]['probabilities']))


def test_diagnostics_identifies_confident_wrong_answers(tmp_path):
    p=tmp_path/'data.jsonl'
    generate_policy_benchmark(p,40)
    rows=[r for r in load_records(p) if r.split=='development']
    predictions=[]
    for record in rows:
        wrong=next(i for i,o in enumerate(record.options) if o.code!=record.answer)
        predictions.append({'id':record.id,'codes':[o.code for o in record.options],
                            'probabilities':[float(i==wrong) for i in range(len(record.options))]})
    result=diagnose(rows,predictions,max_examples=1)
    assert all(v['confident_error_count']==v['n'] for v in result.values())
    assert all(len(v['confident_error_examples'])==1 for v in result.values())


def test_balanced_metrics_expose_majority_class_shortcut(tmp_path):
    p=tmp_path/'data.jsonl'
    generate_policy_benchmark(p,40)
    template=next(r for r in load_records(p) if r.kind=='boolean')
    rows=[]
    predictions=[]
    for i in range(10):
        true_code=next(o.code for o in template.options if o.value is True)
        false_code=next(o.code for o in template.options if o.value is False)
        r=template.model_copy(update={'id':f'example{i}','answer':true_code if i<2 else false_code})
        rows.append(r)
        predictions.append({'id':r.id,'codes':[o.code for o in r.options],
                            'probabilities':[float(o.value is False) for o in r.options]})
    metrics=next(iter(diagnose(rows,predictions).values()))
    assert metrics['balanced_accuracy']==.5
    assert metrics['binary']['positive_prevalence']==.2
    assert metrics['binary']['roc_auc']==.5
    assert metrics['binary']['average_precision']==.2
    assert metrics['binary']['binary_brier']==.2
