"""Complete known-evidence train tasks for existing states without changing evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from minimol.decision_lora import canonical, fingerprint, load_records

TASKS = {'measured_threshold_boolean', 'measured_ordinal_score'}
SOURCE = 'local_malinois_measured_summaries'


def complete_task_coverage(data, evidence, out, *, max_new_records=4000):
    out = Path(out)
    if out.exists():
        raise ValueError('new output directory required')
    base = load_records(data, required_splits=('train', 'development', 'calibration'))
    source = load_records(evidence, required_splits=('train', 'development', 'calibration'))
    if any(r.split == 'test' for r in base+source):
        raise ValueError('closed-test labels cannot be used for train completion')
    if type(max_new_records) is not int or max_new_records < 1:
        raise ValueError('positive integer record budget required')
    anchors = defaultdict(set)
    present = set()
    for record in base:
        if record.split != 'train' or record.source != SOURCE:
            continue
        identity = canonical([record.state, sorted(record.entity_ids), record.license_status])
        anchors[record.group_id].add(identity)
        present.add((record.group_id, record.task, identity))
    additions = []
    ids = {r.id for r in base}
    for record in source:
        if record.split != 'train' or record.source != SOURCE or record.task not in TASKS:
            continue
        if record.group_id not in anchors:
            continue  # No new entities or independent measurements in this repair.
        identity = canonical([record.state, sorted(record.entity_ids), record.license_status])
        if identity not in anchors[record.group_id]:
            raise ValueError('source state/entity/license does not match existing train group')
        key = (record.group_id, record.task, identity)
        if key in present:
            continue
        if record.id in ids:
            raise ValueError('question id collision during completion')
        additions.append(record)
        ids.add(record.id)
        present.add(key)
    if not additions:
        raise ValueError('no missing train tasks for existing evidence states')
    if len(additions) > max_new_records:
        raise ValueError('task completion exceeds explicit record budget')
    out.mkdir(parents=True)
    target = out/'train_dev_cal.jsonl'
    content = Path(data).read_bytes()
    target.write_bytes(content+(b'' if content.endswith(b'\n') else b'\n')+
                       ''.join(canonical(r.model_dump())+'\n' for r in additions).encode())
    after = load_records(target, required_splits=('train', 'development', 'calibration'))
    old_eval = [canonical(r.model_dump()) for r in base if r.split != 'train']
    if old_eval != [canonical(r.model_dump()) for r in after if r.split != 'train']:
        raise AssertionError('evaluation changed')
    manifest = {
        'version': 'task_coverage_repair_v1', 'source_sha256': fingerprint(data),
        'evidence_sha256': fingerprint(evidence), 'artifact_sha256': fingerprint(target),
        'builder_sha256': fingerprint(__file__), 'added_train_records': len(additions),
        'added_by_task': dict(Counter(r.track+'/'+r.task for r in additions)),
        'counts': dict(Counter(r.split for r in after)),
        'unchanged_evaluation_sha256': hashlib.sha256(canonical(old_eval).encode()).hexdigest(),
        'independent_new_measurements': 0, 'test_used': False,
        'license_statuses': sorted({r.license_status for r in after}),
        'scope': 'Train task-coverage repair after development diagnosis. These tasks are now supervised, not cold-task transfer. No independent confirmation or release clearance.',
    }
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--evidence', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--max-new-records', type=int, default=4000)
    print(json.dumps(complete_task_coverage(**vars(p.parse_args())), indent=2))


if __name__ == '__main__':
    main()
