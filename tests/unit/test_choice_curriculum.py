import copy
import json

import pytest

from minimol.data.decision_choice_curriculum import audit_variant, build_curriculum
from minimol.data.decision_compositions import DEV_MASKS, TEST_MASKS, build_compositions
from minimol.decision_lora import load_records


def test_curriculum_keeps_eval_bytes_evidence_groups_and_held_out_rules(tmp_path):
    original = tmp_path/'parent'
    build_compositions(original, train_groups_per_rule=8, eval_groups_per_rule=8)
    source = original/'train_dev_cal.jsonl'
    result = tmp_path/'curriculum'
    manifest = build_curriculum(source, result)
    data = (result/'train_dev_cal.jsonl').read_bytes()
    assert data.startswith(source.read_bytes())
    rows = load_records(source)
    by_id = {r.id: r for r in rows}
    extra = [json.loads(line) for line in data[len(source.read_bytes()):].splitlines()]
    assert len(extra) == manifest['added_training_questions'] > 0
    assert not set(map(int, manifest['added_by_rule_mask'])) & set(DEV_MASKS+TEST_MASKS)
    for record in extra:
        assert record['split'] == 'train'
        parent = by_id[record['id'].split(':constraint_cf:')[0]]
        assert parent.split == 'train'
        assert record['group_id'] == parent.group_id
        assert record['entity_ids'] == parent.entity_ids
    assert manifest['evaluation_unchanged'] and not manifest['test_loaded']
    assert not manifest['training_started']
    with pytest.raises(ValueError, match='new curriculum'):
        build_curriculum(source, result)


def test_counterfactual_audit_rejects_policy_mask_and_evidence_changes(tmp_path):
    from minimol.data.decision_choice_curriculum import variants

    original = tmp_path/'parent'
    build_compositions(original, train_groups_per_rule=8, eval_groups_per_rule=8)
    pairs = [(r, v) for r in load_records(original/'train_dev_cal.jsonl') for v in variants(r)]
    base, variant = pairs[0]
    audit_variant(base, variant)
    changed = copy.deepcopy(variant)
    changed.state['strict_toxicity'] = not changed.state['strict_toxicity']
    with pytest.raises(ValueError, match='conjunction'):
        audit_variant(base, changed)
    changed = copy.deepcopy(variant)
    changed.state['candidates'][0]['activity'] += 1
    with pytest.raises(ValueError, match='evidence'):
        audit_variant(base, changed)
