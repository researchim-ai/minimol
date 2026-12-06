"""Train-only policy counterfactuals on existing disjoint evidence groups."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from minimol.data.decision_challenge import TASKS, number, solve
from minimol.data.decision_compositions import (
    TRAIN_MASKS,
    audit_compositions,
    evidence_key,
    rule_mask,
)
from minimol.decision_lora import DecisionRecord, canonical, fingerprint, load_records

FIELDS = {'toxicity_limit', 'cost_limit', 'minimum_activity'}


def variants(record, *, max_variants=4):
    if record.split != 'train' or record.task != TASKS[0] or not record.id.endswith(':'+TASKS[0]):
        return []
    if type(max_variants) is not int or not 1 <= max_variants <= 8:
        raise ValueError('one to eight bounded variants allowed')
    state = record.state
    before = solve(state, record.task)
    if before == 'abstain':
        return []
    proposals = []
    for index, candidate in enumerate(state['candidates']):
        targets = [('toxicity_limit', candidate['toxicity'])]
        if state['use_cost_limit']:
            targets.append(('cost_limit', candidate['cost']))
        if state['use_minimum_activity']:
            targets.append(('minimum_activity', number(candidate['activity'])/number(state['activity_scale'])))
        for field, value in targets:
            if value is None:
                continue
            for delta in ['-0.001', '0', '0.001']:
                changed = copy.deepcopy(state)
                changed[field] = float(number(value)+number(delta))
                after = solve(changed, record.task)
                if after != before:
                    identity = hashlib.sha256(canonical(changed).encode()).hexdigest()
                    proposals.append((identity, f'{field}:{index}:{delta}', changed, after))
    # Hash order balances candidates/fields without looking at any dev error row.
    result, seen = [], set()
    for identity, tag, changed, gold in sorted(proposals):
        if identity in seen:
            continue
        seen.add(identity)
        item = record.model_dump()
        item.update(id=record.id+':constraint_cf:'+tag, state=changed,
            answer=next(o.code for o in record.options if o.value == gold),
            template_family='choice_constraint_counterfactual_v1',
            case_tags=record.case_tags+['train_constraint_counterfactual'])
        result.append(DecisionRecord.model_validate(item))
        if len(result) == max_variants:
            break
    return result


def audit_variant(base, variant):
    if base.split != 'train' or variant.split != 'train' or variant.group_id != base.group_id:
        raise ValueError('counterfactual must remain in its original training group')
    if variant.task != base.task or variant.options != base.options or variant.entity_ids != base.entity_ids:
        raise ValueError('question options or evidence identity changed')
    if evidence_key(base.state) != evidence_key(variant.state) or rule_mask(variant.state) not in TRAIN_MASKS or rule_mask(base.state) != rule_mask(variant.state):
        raise ValueError('evidence or held-out rule conjunction changed')
    changed = {k for k in base.state.keys() | variant.state.keys() if base.state.get(k) != variant.state.get(k)}
    if len(changed) != 1 or not changed <= FIELDS:
        raise ValueError('exactly one permitted numeric policy boundary must change')
    field = next(iter(changed))
    if field == 'cost_limit' and not base.state['use_cost_limit'] or field == 'minimum_activity' and not base.state['use_minimum_activity']:
        raise ValueError('inactive boundary does not create a meaningful pair')
    gold = next(o.value for o in variant.options if o.code == variant.answer)
    if gold != solve(variant.state, variant.task) or gold == solve(base.state, base.task):
        raise ValueError('counterfactual must change the independently solved answer')


def build_curriculum(data, out, *, max_variants=4):
    source = Path(data)
    out = Path(out)
    if out.exists():
        raise ValueError('new curriculum directory required')
    audit_compositions(source)
    rows = load_records(source, required_splits=('train', 'development', 'calibration'))
    if any(r.split == 'test' for r in rows):
        raise ValueError('sealed test is outside curriculum preparation')
    additions = []
    for record in rows:
        for variant in variants(record, max_variants=max_variants):
            audit_variant(record, variant)
            additions.append(variant)
    if not additions:
        raise ValueError('no answer-changing training counterfactuals')
    # Preserve every original byte, including evaluation records. No dev states
    # or IDs enter the appended training questions.
    original = source.read_bytes()
    if original and not original.endswith(b'\n'):
        raise ValueError('input must have a final newline')
    out.mkdir(parents=True)
    target = out/'train_dev_cal.jsonl'
    target.write_bytes(original+b''.join((canonical(r.model_dump())+'\n').encode() for r in additions))
    manifest = {'version': 'choice_constraint_curriculum_v1', 'parent_data_sha256': fingerprint(source),
        'data_sha256': fingerprint(target), 'builder_sha256': fingerprint(__file__),
        'added_training_questions': len(additions), 'max_variants_per_group': max_variants,
        'added_training_groups': len({r.group_id for r in additions}),
        'added_by_rule_mask': dict(Counter(rule_mask(r.state) for r in additions)),
        'added_by_original_case': dict(Counter(r.case_tags[0] for r in additions)),
        'original_bytes_preserved': True, 'evaluation_unchanged': True, 'test_loaded': False,
        'training_started': False, 'license_status': 'PROJECT_GENERATED_SYNTHETIC',
        'scope': 'Development-motivated curriculum proposal; no new evaluation set, quality claim or training budget. Existing underlying evidence/split memberships retained; only active numeric policy boundaries change.'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest
