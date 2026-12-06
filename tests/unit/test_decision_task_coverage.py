import pytest

from minimol.data.decision_task_coverage import SOURCE, complete_task_coverage
from minimol.decision_lora import canonical, generate_policy_benchmark, load_records


def fixture(tmp_path, *, mismatch=False, closed_test=False):
    path = tmp_path/'original.jsonl'
    generate_policy_benchmark(path, 80)
    source = []
    for record in load_records(path):
        item = record.model_dump()
        item.update(source=SOURCE, track='evidence_decision', license_status='LOCAL_USE')
        item['task'] = {'threshold_boolean': 'measured_threshold_boolean',
                        'ordinal_score': 'measured_ordinal_score'}.get(record.task, 'measured_assay_choice')
        if item['split'] == 'test':
            if not closed_test:
                continue
        source.append(item)
    base = [r for r in source if r['split'] != 'train' or r['task'] == 'measured_assay_choice']
    evidence = [dict(r) for r in source]
    if mismatch:
        row = next(r for r in evidence if r['split'] == 'train' and r['task'] == 'measured_ordinal_score')
        row['entity_ids'] = ['wrong_entity']
    for name, rows in [('base', base), ('evidence', evidence)]:
        (tmp_path/(name+'.jsonl')).write_text(''.join(canonical(r)+'\n' for r in rows))
    return tmp_path/'base.jsonl', tmp_path/'evidence.jsonl'


def test_only_existing_train_states_gain_missing_tasks(tmp_path):
    base, evidence = fixture(tmp_path)
    result = complete_task_coverage(base, evidence, tmp_path/'completed')
    before = load_records(base)
    after = load_records(tmp_path/'completed/train_dev_cal.jsonl')
    assert result['added_train_records'] == 2*len({r.group_id for r in before if r.split == 'train'})
    assert [r for r in before if r.split != 'train'] == [r for r in after if r.split != 'train']
    assert {r.group_id for r in after} == {r.group_id for r in before}
    assert result['independent_new_measurements'] == 0
    assert result['license_statuses'] == ['LOCAL_USE']
    with pytest.raises(ValueError, match='no missing'):
        complete_task_coverage(tmp_path/'completed/train_dev_cal.jsonl', evidence, tmp_path/'again')


@pytest.mark.parametrize('failure', ['mismatch', 'closed_test', 'budget'])
def test_fail_closed_on_provenance_test_or_budget(tmp_path, failure):
    base, evidence = fixture(tmp_path, mismatch=failure == 'mismatch', closed_test=failure == 'closed_test')
    with pytest.raises(ValueError):
        complete_task_coverage(base, evidence, tmp_path/'completed',
                               max_new_records=1 if failure == 'budget' else 4000)
    assert not (tmp_path/'completed').exists()
