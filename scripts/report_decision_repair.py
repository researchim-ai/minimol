#!/usr/bin/env python3
"""Bounded observer for a frozen repair workflow; never trains or promotes models."""
from __future__ import annotations

import argparse
import fcntl
import math
import time
from pathlib import Path

from minimol.decision_lora import fingerprint
from minimol.evaluation.decision_repair import read, repair_snapshot
from minimol.training.decision_workflow import atomic_json


def observe(stage, out, *, manifest=None, watch=False, poll_seconds=30):
    stage, out = Path(stage), Path(out)
    if not math.isfinite(poll_seconds) or poll_seconds < 1:
        raise ValueError('positive finite poll interval required')
    if watch and not manifest:
        raise ValueError('watch requires a pinned observer manifest')
    frozen = read(manifest) if manifest else None
    digest = fingerprint(manifest) if manifest else None
    plan = read(stage/'execution_plan.json')
    workflow = read(stage/'execution/status.json')
    protected = set(plan['input_hashes']) | {p for j in plan['jobs'] for p in j['expected_outputs']}
    protected |= {str(stage/'execution_plan.json'), str(stage/'execution/status.json'), str(stage/'experiment.json')}
    if manifest:
        protected.add(str(manifest))
    if out.resolve() in {Path(p).resolve() for p in protected}:
        raise ValueError('observer output would overwrite experiment evidence')
    if frozen and Path(frozen['stage']).resolve() != stage.resolve():
        raise ValueError('observer is bound to another stage')
    if frozen and (not math.isfinite(frozen['deadline_unix']) or not frozen['input_hashes']):
        raise ValueError('finite deadline and pinned inputs required')
    if frozen and frozen['deadline_unix'] > workflow['started_unix']+plan['max_wall_seconds']:
        raise ValueError('observer deadline exceeds original stage budget')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            changed = []
            if frozen:
                if fingerprint(manifest) != digest:
                    changed.append(str(manifest))
                for path, expected in frozen['input_hashes'].items():
                    if not Path(path).is_file() or fingerprint(path) != expected:
                        changed.append(path)
            if changed:
                report = {'repair_decision': 'NO_GO', 'release_decision': 'NOT_READY',
                          'watcher_status': 'inputs_changed', 'changed': changed}
            else:
                report = repair_snapshot(stage)
                report['watcher_status'] = 'snapshot'
            report['observed_unix'] = time.time()
            terminal = report['repair_decision'] != 'PENDING'
            if watch and not terminal:
                report['watcher_status'] = 'waiting' if time.time() < frozen['deadline_unix'] else 'deadline_reached'
            atomic_json(out, report)
            if not watch or terminal or report['watcher_status'] == 'deadline_reached':
                return report
            time.sleep(min(poll_seconds, max(.01, frozen['deadline_unix']-time.time())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--manifest')
    p.add_argument('--watch', action='store_true')
    p.add_argument('--poll-seconds', type=float, default=30)
    args = p.parse_args()
    print(observe(**vars(args))['repair_decision'])


if __name__ == '__main__':
    main()
