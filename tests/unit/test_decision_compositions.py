import copy
import importlib.util
import json

import pytest

from minimol.data.decision_challenge import TASKS, solve
from minimol.data.decision_compositions import (
    DEV_MASKS,
    TEST_MASKS,
    TRAIN_MASKS,
    audit_compositions,
    build_compositions,
    rule_mask,
)
from minimol.decision_lora import canonical, load_records, messages


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path/'data'
    manifest = build_compositions(root, train_groups_per_rule=8, eval_groups_per_rule=8)
    return root, manifest


def test_actual_conjunctions_held_out_with_all_features_present_in_train(dataset):
    root, manifest = dataset
    report = audit_compositions(root/'train_dev_cal.jsonl')
    assert report['status'] == 'PASS'
    assert report['rule_masks']['train'] == list(TRAIN_MASKS)
    assert report['rule_masks']['development'] == list(DEV_MASKS)
    assert set(TRAIN_MASKS).isdisjoint(DEV_MASKS+TEST_MASKS)
    assert set(DEV_MASKS).isdisjoint(TEST_MASKS)
    for bit in range(4):
        assert {bool(mask & (1 << bit)) for mask in TRAIN_MASKS} == {False, True}
        for other in range(bit+1, 4):
            assert len({(bool(mask & (1 << bit)), bool(mask & (1 << other))) for mask in TRAIN_MASKS}) == 4
    assert manifest['counts'] == {'train': 12*8*11, 'development': 2*8*3, 'calibration': 2*8*3, 'test': 2*8*3}
    assert report['sealed_test_loaded'] is False


def test_validation_does_not_load_sealed_test_and_build_is_reproducible(tmp_path, monkeypatch):
    import minimol.data.decision_compositions as module

    calls = []
    original = module.load_records

    def checked(path, **kwargs):
        assert str(path).endswith('train_dev_cal.jsonl')
        calls.append(str(path))
        return original(path, **kwargs)

    monkeypatch.setattr(module, 'load_records', checked)
    first, second = tmp_path/'first', tmp_path/'second'
    for root in [first, second]:
        build_compositions(root, train_groups_per_rule=8, eval_groups_per_rule=8)
    assert len(calls) == 2
    assert (first/'train_dev_cal.jsonl').read_bytes() == (second/'train_dev_cal.jsonl').read_bytes()
    # Hashes are constructed while writing test; no test records need to be parsed.
    a, b = [json.loads((p/'manifest.json').read_text()) for p in [first, second]]
    assert a['sealed_test_sha256'] == b['sealed_test_sha256']


def test_threshold_pairs_options_and_balanced_evaluation_are_correct(dataset):
    root, _ = dataset
    rows = load_records(root/'train_dev_cal.jsonl')
    for row in rows:
        expected = solve(row.state, row.task)
        gold = next(o.value for o in row.options if o.code == row.answer)
        assert type(expected) is type(gold) and expected == gold
        if ':threshold_' in row.id:
            assert row.split == 'train'
            assert gold is row.id.endswith('lower')
        assert 'case_tags' not in messages(row)[1]['content']
        assert 'rule_mask_' not in messages(row)[1]['content']
    report = audit_compositions(root/'train_dev_cal.jsonl')
    for key, counts in report['base_label_counts'].items():
        if key.startswith(('development/', 'calibration/')) and key.endswith(TASKS[2]):
            assert set(counts) == {'str:low', 'str:medium', 'str:high'}
            assert max(counts.values())-min(counts.values()) <= 1


@pytest.mark.parametrize('failure', ['mask', 'label', 'missing_variant', 'entity'])
def test_audit_rejects_split_label_variant_and_identity_failures(dataset, failure):
    root, _ = dataset
    rows = [r.model_dump() for r in load_records(root/'train_dev_cal.jsonl')]
    if failure == 'mask':
        row = next(r for r in rows if r['split'] == 'development')
        # Put a train signature into a held-out development state.
        row['state'] = copy.deepcopy(next(r['state'] for r in rows if r['split'] == 'train'))
        assert rule_mask(row['state']) in TRAIN_MASKS
    elif failure == 'label':
        rows[0]['answer'] = next(o['code'] for o in rows[0]['options'] if o['code'] != rows[0]['answer'])
    elif failure == 'missing_variant':
        rows.pop(3)
    else:
        rows[0]['entity_ids'] = ['fake']
    target = root/'broken.jsonl'
    target.write_text(''.join(canonical(r)+'\n' for r in rows))
    with pytest.raises(ValueError):
        audit_compositions(target)


def evaluator():
    spec = importlib.util.spec_from_file_location('composition_evaluator_test', 'scripts/evaluate_decision_compositions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_compositions


def test_full_dataset_controls_and_paired_scoring(dataset):
    root, _ = dataset
    evaluate = evaluator()
    data = root/'train_dev_cal.jsonl'
    uniform = root/'uniform.json'
    evaluate(data, uniform, kind='uniform')
    report = evaluate(data, root/'rule.json', kind='rule', baseline=uniform)
    assert all(v['accuracy'] == 1 for v in report['metrics'].values())
    assert report['choice_constraint_violation_rate'] == 0.
    assert all(v['ci95'][1] < 0 for v in report['paired_comparison'].values())
    assert report['split'] == 'development'
    with pytest.raises(ValueError, match='sealed test'):
        evaluate(data, root/'test.json', kind='rule', split='test')


def test_evaluation_rejects_mismatched_predictions_and_calibration(dataset):
    root, _ = dataset
    evaluate = evaluator()
    data = root/'train_dev_cal.jsonl'
    report = evaluate(data, root/'rule.json', kind='rule')
    report['data_sha256'] = '0'*64
    raw = root/'raw.json'
    raw.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='data/split'):
        evaluate(data, root/'bad.json', predictions=raw)
    report = json.loads((root/'rule.json').read_text())
    report['scoring_identity'] = {'adapter_sha256': 'correct'}
    raw.write_text(json.dumps(report))
    calibration = root/'calibration.json'
    calibration.write_text(json.dumps({'data_sha256': report['data_sha256'], 'fit_split': 'calibration',
                                       'identity': {'adapter_sha256': 'wrong'}, 'temperature': 1.}))
    with pytest.raises(ValueError, match='calibration identity'):
        evaluate(data, root/'badcal.json', predictions=raw, calibration=calibration)
    fitted = json.loads(calibration.read_text())
    fitted['identity'] = report['scoring_identity']
    calibration.write_text(json.dumps(fitted))
    report['predictions'][0]['probabilities'][0] = -.1
    raw.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='categorical probabilities'):
        evaluate(data, root/'negative.json', predictions=raw, calibration=calibration)
