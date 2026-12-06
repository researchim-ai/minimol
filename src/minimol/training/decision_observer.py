"""Read-only, source-pinned, deadline-bound observation of a stage verdict."""
from __future__ import annotations

import fcntl
import math
import time
from pathlib import Path

from minimol.decision_lora import fingerprint
from minimol.evaluation.composition_quality import read
from minimol.training.decision_workflow import atomic_json


def observe_stage(stage, out, snapshot, *, manifest=None, watch=False, poll_seconds=30):
    stage, out = Path(stage), Path(out)
    if not math.isfinite(poll_seconds) or not 1 <= poll_seconds <= 60:
        raise ValueError('poll interval must be finite and between 1 and 60 seconds')
    if watch and not manifest:
        raise ValueError('watch requires pinned sources and an original stage deadline')
    plan, workflow = read(stage/'execution_plan.json'), read(stage/'execution/status.json')
    frozen = read(manifest) if manifest else None
    digest = fingerprint(manifest) if manifest else None
    protected = set(plan['input_hashes']) | {p for j in plan['jobs'] for p in j['expected_outputs']}
    protected.update(str(stage/p) for p in ['execution_plan.json', 'execution/status.json', 'experiment.json'])
    if frozen:
        protected.update(frozen['input_hashes'])
        protected.add(str(manifest))
        if Path(frozen['stage']).resolve() != stage.resolve():
            raise ValueError('observer bound to another stage')
        deadline = frozen['deadline_unix']
        if (not math.isfinite(deadline) or deadline > workflow['started_unix']+plan['max_wall_seconds']
                or not frozen['input_hashes']):
            raise ValueError('invalid or extended observer deadline')
    if out.resolve() in {Path(p).resolve() for p in protected}:
        raise ValueError('observer output would overwrite experiment evidence')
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
                report = {'development_decision': 'NO_GO', 'release_decision': 'NOT_READY',
                          'watcher_status': 'inputs_changed', 'changed': changed}
            else:
                try:
                    report = snapshot(stage)
                except Exception as error:
                    report = {'development_decision': 'NO_GO', 'release_decision': 'NOT_READY',
                              'observer_error': repr(error)}
                report['watcher_status'] = 'snapshot'
            terminal = report['development_decision'] != 'PENDING'
            if watch and not terminal:
                report['watcher_status'] = 'waiting' if time.time() < deadline else 'deadline_reached'
            report['observed_unix'] = time.time()
            atomic_json(out, report)
            if not watch or terminal or report['watcher_status'] == 'deadline_reached':
                return report
            time.sleep(min(poll_seconds, max(.01, deadline-time.time())))
