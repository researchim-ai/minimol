"""Exploratory synthetic challenge with rule compositions absent from policy v1.

There is no training partition and no closed test in this artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

from minimol.decision_lora import DecisionRecord, Option, canonical, fingerprint, load_records

VERSION = 'minimol_compositional_policy_v1'
FAMILIES = ('minimize_cost', 'coupled_constraints', 'strict_boundary', 'inactive_missing',
            'active_missing', 'scaled_boundaries', 'none_feasible', 'composed_tie')
TASKS = ('compositional_choice', 'compositional_boolean', 'compositional_ordinal')


def number(value):
    return Decimal(str(value))


def eligible(candidate, state):
    activity = number(candidate['activity'])/number(state['activity_scale'])
    toxicity = candidate['toxicity']
    if toxicity is None:
        return False
    safe = number(toxicity) < number(state['toxicity_limit']) if state['strict_toxicity'] else number(toxicity) <= number(state['toxicity_limit'])
    return (safe and (not state['use_cost_limit'] or candidate['cost'] is not None
                     and number(candidate['cost']) <= number(state['cost_limit']))
            and (not state['use_minimum_activity'] or activity >= number(state['minimum_activity'])))


def solve(state, task):
    """Gold-free reference solver; arithmetic at boundaries uses decimal values."""
    first = number(state['candidates'][0]['activity'])/number(state['activity_scale'])
    if task == 'compositional_boolean':
        threshold = number(state['activity_threshold'])
        return first >= threshold if state['inclusive_threshold'] else first > threshold
    if task == 'compositional_ordinal':
        low, high = map(number, state['ordinal_boundaries'])
        return 'low' if first < low else 'medium' if first < high else 'high'
    if task != 'compositional_choice':
        raise ValueError('unknown compositional task')
    needs_cost = state['use_cost_limit'] or state['objective'] == 'minimize_cost'
    if state['evidence_conflict'] or any(c['toxicity'] is None or needs_cost and c['cost'] is None for c in state['candidates']):
        return 'abstain'
    candidates = [c for c in state['candidates'] if eligible(c, state)]
    if not candidates:
        return 'none'
    key = 'cost' if state['objective'] == 'minimize_cost' else 'activity'
    values = [number(c[key]) for c in candidates]
    best = min(values) if key == 'cost' else max(values)
    winners = [c['id'] for c, value in zip(candidates, values, strict=True) if value == best]
    return winners[0] if len(winners) == 1 else 'tie'


def build_challenge(out, *, groups_per_family=16, seed=73):
    out = Path(out)
    if out.exists():
        raise ValueError('new challenge directory required')
    if type(groups_per_family) is not int or groups_per_family < 4:
        raise ValueError('at least four groups per family required')
    rng = random.Random(seed)
    records = []
    for family in FAMILIES:
        for index in range(groups_per_family):
            group = f'{VERSION}:{seed}:{family}:{index}'
            names = rng.sample(list('JKLMNPQRSTUVWXYZ'), 3)
            scale = [1, 10, 1000, .01][index % 4]
            # Construct a witness answer before asking the independent solver to verify it.
            candidates = [dict(id=f'item_{n}', activity=a*scale, toxicity=t, cost=c)
                          for n, a, t, c in zip(names, [3., 2., 1.], [.1, .2, .3], [9., 2., 4.], strict=True)]
            state = dict(candidates=candidates, activity_scale=scale, toxicity_limit=.5,
                         cost_limit=5., minimum_activity=.5, strict_toxicity=False,
                         use_cost_limit=False, use_minimum_activity=False,
                         objective='maximize_activity', evidence_conflict=False,
                         inclusive_threshold=bool(index % 2), ordinal_boundaries=[0., 1.])
            if family == 'minimize_cost':
                state['objective'] = 'minimize_cost'
                expected = candidates[1]['id']
            elif family == 'coupled_constraints':
                state.update(use_cost_limit=True, use_minimum_activity=True)
                candidates[1]['toxicity'] = .9
                expected = candidates[2]['id']
            elif family == 'strict_boundary':
                state['strict_toxicity'] = True
                candidates[0]['toxicity'] = state['toxicity_limit']
                expected = candidates[1]['id']
            elif family == 'inactive_missing':
                candidates[0]['cost'] = None
                expected = candidates[0]['id']
            elif family == 'active_missing':
                state['use_cost_limit'] = True
                candidates[2]['cost'] = None
                expected = 'abstain'
            elif family == 'none_feasible':
                state.update(use_cost_limit=True, use_minimum_activity=True, minimum_activity=2.5)
                expected = 'none'
            elif family == 'composed_tie':
                state.update(objective='minimize_cost', use_cost_limit=True, use_minimum_activity=True)
                candidates[2]['cost'] = candidates[1]['cost']
                expected = 'tie'
            else:
                expected = candidates[0]['id']
            # Vary values without changing the analytically constructed choice witness.
            # Decimal multiplication avoids unit-conversion artifacts at exact boundaries.
            shift = rng.randint(-10, 10)/10
            for candidate in candidates:
                candidate['activity'] = float((number(candidate['activity'])/number(scale)+number(shift))*number(scale))
            state['minimum_activity'] = float(number(state['minimum_activity'])+number(shift))
            rng.shuffle(candidates)
            first = number(candidates[0]['activity'])/number(scale)
            state['activity_threshold'] = float(first+number([-.01, 0., 0., .01][index % 4]))
            state['ordinal_boundaries'] = [float(number(shift)), float(number(shift)+1)]
            if family == 'scaled_boundaries':
                # Include both exact low/high boundaries as well as neighboring bins.
                first_value = number(shift)+number([-.01, 0., 1., 1.01][index % 4])
                candidates[0]['activity'] = float(first_value*number(scale))
                state['activity_threshold'] = float(first_value)
                # The manipulated first candidate can change the choice winner.
                ranked = sorted(candidates, key=lambda c: -number(c['activity']))
                expected = 'tie' if ranked[0]['activity'] == ranked[1]['activity'] else ranked[0]['id']
            comparator = '<' if state['strict_toxicity'] else '<='
            eligibility = f'toxicity {comparator} toxicity_limit'
            if state['use_cost_limit']:
                eligibility += ' AND cost <= cost_limit'
            if state['use_minimum_activity']:
                eligibility += ' AND activity / activity_scale >= minimum_activity'
            objective = 'minimizing cost' if state['objective'] == 'minimize_cost' else 'maximizing activity'
            choice_question = (f'Eligible means {eligibility}. Select eligible item {objective}. '
                               'Any missing required value or evidence_conflict means abstain; '
                               'no eligible item means none; equal best values mean tie. '
                               'Cost is required only when used by eligibility or objective.')
            comparison = '>=' if state['inclusive_threshold'] else '>'
            questions = [
                (TASKS[0], 'choice', choice_question,
                 [c['id'] for c in candidates]+['none', 'tie', 'abstain'], expected, None),
                (TASKS[1], 'boolean', f'Is first listed item activity / activity_scale {comparison} activity_threshold? Ignore eligibility.',
                 [False, True], None, None),
                (TASKS[2], 'ordinal_score', 'Bin first listed item activity / activity_scale: low below ordinal_boundaries[0]; medium from [0] inclusive to [1] exclusive; high from [1] inclusive. Ignore eligibility.',
                 ['low', 'medium', 'high'], None, ['low', 'medium', 'high']),
            ]
            for task, kind, question, values, witness, bins in questions:
                gold = solve(state, task)
                if task == TASKS[0] and (type(gold) is not type(witness) or gold != witness):
                    raise AssertionError('constructed choice witness disagrees with solver')
                rng.shuffle(values)
                options = [Option(code=chr(65+i), value=v, description=str(v)) for i, v in enumerate(values)]
                records.append(DecisionRecord(
                    id=f'{group}:{task}', group_id=group, entity_ids=[group+':'+c['id'] for c in candidates],
                    split='development', task=task, kind=kind, track='synthetic_policy', source=VERSION,
                    license_status='PROJECT_GENERATED_SYNTHETIC', schema_version='minimol.decision.v1',
                    units='synthetic activity / activity_scale; dimensionless toxicity; synthetic cost',
                    state=json.loads(canonical(state)), question=question, options=options, ordinal_bins=bins,
                    answer=next(o.code for o in options if type(o.value) is type(gold) and o.value == gold),
                    template_family='compositional_v1:'+family, case_tags=[family, 'exploratory_rule_composition']))
    out.mkdir(parents=True)
    target = out/'development.jsonl'
    target.write_text(''.join(canonical(r.model_dump())+'\n' for r in records))
    load_records(target, required_splits=('development',))
    manifest = dict(version=VERSION, seed=seed, groups_per_family=groups_per_family,
                    groups=len(FAMILIES)*groups_per_family, questions=len(records),
                    family_question_counts=dict(Counter(r.case_tags[0] for r in records)),
                    artifact_sha256=fingerprint(target), source_sha256=fingerprint(__file__),
                    public_requests_sha256=hashlib.sha256(canonical([
                        {'state': r.state, 'question': r.question, 'options': [o.model_dump() for o in r.options]}
                        for r in records]).encode()).hexdigest(),
                    training_partition=False, closed_test_loaded=False,
                    scope='Exploratory synthetic rule compositions, generated after policy-v1 development. No independent test, biological validation or expert review claim.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--groups-per-family', type=int, default=16)
    p.add_argument('--seed', type=int, default=73)
    print(json.dumps(build_challenge(**vars(p.parse_args())), indent=2))


if __name__ == '__main__':
    main()
