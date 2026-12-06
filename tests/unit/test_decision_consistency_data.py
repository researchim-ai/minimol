from minimol.data.decision_benchmark import build_benchmark
from minimol.data.decision_consistency import augment_consistency
from minimol.decision_lora import canonical, load_records


def test_train_counterfactual_labels_and_eval_are_unchanged(tmp_path):
    source=tmp_path/'source'
    build_benchmark(source,train_groups=8,development_groups=8,calibration_groups=8,test_groups=8)
    data=source/'train_dev_cal.jsonl'
    result=augment_consistency(data,tmp_path/'augmented')
    before=load_records(data)
    after=load_records(tmp_path/'augmented/train_dev_cal.jsonl')
    assert [canonical(r.model_dump()) for r in before if r.split!='train']==[canonical(r.model_dump()) for r in after if r.split!='train']
    added=[r for r in after if ':consistency_' in r.id]
    assert all(r.split=='train' for r in added)
    pairs=[r for r in added if ':consistency_threshold_' in r.id]
    for record in pairs:
        gold=next(o.value for o in record.options if o.code==record.answer)
        assert gold is record.id.endswith('_below')
    assert result['monotonic_pairs']==8
    assert result['independent_new_measurements']==0
