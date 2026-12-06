import json

import pytest

from minimol.data.decision_benchmark import build_benchmark, solve_policy
from minimol.decision_lora import canonical, load_records
from minimol.evaluation.decision_benchmark import evaluate, paired_comparison


def test_manifest_seals_test_and_rule_verifies_cases(tmp_path):
    out = tmp_path/'benchmark'
    manifest = build_benchmark(out, train_groups=16, development_groups=8, calibration_groups=8, test_groups=8)
    train = load_records(out/'train_dev_cal.jsonl', required_splits=('train','development','calibration'))
    sealed = load_records(out/'sealed_test_labels.jsonl', required_splits=('test',))
    assert all(r.split != 'test' for r in train)
    assert not {r.group_id for r in train} & {r.group_id for r in sealed}
    assert not {r.template_family for r in train} & {r.template_family for r in sealed}
    assert manifest['counts']['test'] == 24
    assert len({canonical(r.state) for r in train}) == 32
    for record in train:
        actual = next(o.value for o in record.options if o.code == record.answer)
        assert solve_policy(record) == actual
    with pytest.raises(ValueError, match='new directory'):
        build_benchmark(out)
    assert json.loads((out/'manifest.json').read_text())['test_evaluated'] is False


def test_paired_cluster_ci_and_risk(tmp_path):
    out = tmp_path/'benchmark'
    build_benchmark(out, train_groups=8, development_groups=8, calibration_groups=8, test_groups=8)
    records = [r for r in load_records(out/'train_dev_cal.jsonl') if r.split == 'development']
    gold = [{'id':r.id, 'codes':[o.code for o in r.options],
             'probabilities':[float(o.code == r.answer) for o in r.options]} for r in records]
    chance = [{'id':r.id, 'codes':[o.code for o in r.options],
               'probabilities':[1/len(r.options)]*len(r.options)} for r in records]
    metrics = evaluate(records, gold)
    assert all(v['accuracy'] == 1 and v['risk_coverage']['0.5']['risk'] == 0 for v in metrics.values())
    ci = paired_comparison(records, gold, chance, replicates=100)
    assert all(v['ci95'][1] < 0 for v in ci.values())
    identical = paired_comparison(records, gold, gold, replicates=100)
    assert all(v['ci95'] == [0.,0.] for v in identical.values())
