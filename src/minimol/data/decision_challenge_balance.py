"""Balance ordinal labels in the exploratory challenge without changing candidate evidence.

This is a linked revision of the same groups, not additional independent evidence.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from minimol.data.decision_challenge import TASKS, VERSION, number, solve
from minimol.decision_lora import DecisionRecord, canonical, fingerprint, load_records


def balance_challenge(data, out):
    out = Path(out)
    if out.exists():
        raise ValueError('new balanced challenge directory required')
    original = load_records(data, required_splits=('development',))
    grouped = defaultdict(list)
    for record in original:
        if record.split != 'development' or record.source != VERSION:
            raise ValueError('only exploratory compositional development can be revised')
        grouped[record.group_id].append(record)
    counts = Counter()
    output = []
    labels = defaultdict(Counter)
    for rows in grouped.values():
        if {r.task for r in rows} != set(TASKS) or len(rows) != len(TASKS):
            raise ValueError('every group must contain exactly the three challenge tasks')
        if len({canonical(r.state) for r in rows}) != 1 or len({r.case_tags[0] for r in rows}) != 1:
            raise ValueError('inconsistent group state/family')
        family = rows[0].case_tags[0]
        phase = counts[family] % 6
        counts[family] += 1
        first = number(rows[0].state['candidates'][0]['activity'])/number(rows[0].state['activity_scale'])
        label = ['low', 'medium', 'high'][phase % 3]
        if label == 'low':
            lower = first+Decimal('.01' if phase == 0 else '.5')
            upper = lower+1
        elif label == 'medium':
            lower = first if phase == 1 else first-Decimal('.5')
            upper = first+1
        else:
            upper = first if phase == 2 else first-Decimal('.01')
            lower = upper-1
        for record in rows:
            item = record.model_dump()
            item['state']['ordinal_boundaries'] = [float(lower), float(upper)]
            previous = next(o.value for o in record.options if o.code == record.answer)
            expected = label if record.task == TASKS[2] else previous
            actual = solve(item['state'], record.task)
            if type(actual) is not type(expected) or actual != expected:
                raise AssertionError('balanced revision changed unrelated task or boundary witness')
            item['answer'] = next(o.code for o in record.options if type(o.value) is type(expected) and o.value == expected)
            item['case_tags'].append('ordinal_label_balanced_revision')
            output.append(DecisionRecord.model_validate(item))
            if record.task == TASKS[2]:
                labels[family][label] += 1
    out.mkdir(parents=True)
    target = out/'development.jsonl'
    target.write_text(''.join(canonical(r.model_dump())+'\n' for r in output))
    manifest = {'version': 'compositional_policy_balanced_v1', 'parent_sha256': fingerprint(data),
                'artifact_sha256': fingerprint(target), 'builder_sha256': fingerprint(__file__),
                'rule_builder_sha256': fingerprint(Path(__file__).with_name('decision_challenge.py')),
                'groups': len(grouped), 'questions': len(output), 'family_ordinal_labels': dict(labels),
                'same_group_entity_ids_as_parent': True, 'new_independent_entities': 0,
                'development_only': True, 'test_loaded': False,
                'scope': 'Exploratory linked revision after label-distribution audit. Only ordinal boundaries/labels change; same underlying entities, not an independent test.'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    print(json.dumps(balance_challenge(**vars(p.parse_args())), indent=2))


if __name__ == '__main__':
    main()
