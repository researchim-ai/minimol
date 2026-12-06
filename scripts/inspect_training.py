#!/usr/bin/env python3
"""Read-only host training status without importing torch or loading datasets."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def process_state(pid, *, token=None, boot_id=None, proc=Path('/proc')):
    if not isinstance(pid, int) or pid <= 0:
        return 'unknown'
    try:
        boot = (proc/'sys/kernel/random/boot_id').read_text().strip()
        if boot_id is not None and boot_id != boot:
            return 'previous_boot'
        stat = (proc/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return 'exited'
        if token is None:
            return 'unverified_pid'
        return 'alive' if stat[19] == str(token) else 'pid_reused'
    except (OSError, IndexError):
        return 'exited'


def stage_snapshot(stage, *, proc=Path('/proc')):
    stage = Path(stage)
    journal = read(stage/'execution/status.json')
    if journal is None:
        return {'stage': str(stage), 'status': 'missing_or_invalid_journal'}
    pid = journal.get('coordinator_pid')
    records = [read(p) for p in stage.glob('coordinator*process.json')]
    matches = [r for r in records if r and r.get('pid') == pid]
    record = max(matches, key=lambda r: r.get('launched_unix', 0)) if matches else {}
    coordinator = process_state(pid, token=record.get('start_token'), boot_id=record.get('boot_id'), proc=proc)
    child = journal.get('child') or {}
    worker = process_state(child.get('pid'), token=child.get('start_token'),
                           boot_id=record.get('boot_id'), proc=proc)
    declared = journal.get('status')
    effective = declared
    if declared == 'running':
        if coordinator in {'exited', 'pid_reused', 'previous_boot'} or worker in {'exited', 'pid_reused', 'previous_boot'}:
            effective = 'interrupted_or_stale'
        elif coordinator != 'alive' or (child and worker != 'alive'):
            effective = 'running_unverified'
    result = {'stage': str(stage), 'status': effective, 'declared_status': declared,
              'current_job': journal.get('current_job'), 'coordinator': coordinator,
              'worker': worker, 'completed_jobs': list(journal.get('completed', {})),
              'recorded_active_seconds': journal.get('elapsed_seconds'),
              'recorded_active_seconds_note': 'Journal snapshot; live attempt time may not yet be persisted.'}
    if effective == 'failed':
        result['error'] = journal.get('error')
    quality = read(stage/'quality/latest.json')
    if quality:
        attempts = journal.get('attempts', [])
        latest_start = max((a.get('started_unix', 0) for a in attempts), default=journal.get('started_unix', 0))
        stale = quality.get('observed_unix', 0) < latest_start
        result['quality'] = {'decision': quality.get('development_decision'), 'stale': stale,
                             'release_decision': quality.get('release_decision')}
    return result


def snapshot(stages, *, gpu=False):
    now = time.time()
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, _, rest = line.partition(':')
        if key in {'MemAvailable', 'MemTotal', 'SwapFree', 'SwapTotal'}:
            memory[key+'_KiB'] = int(rest.split()[0])
    report = {'observed_unix': now, 'host_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
              'memory': memory, 'stages': [stage_snapshot(s) for s in stages],
              'scope': 'Read-only local host observation; no training, notifications, artifact promotion or sealed-test access.'}
    if gpu:
        try:
            completed = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                                        '--format=csv'], capture_output=True, text=True, timeout=5, check=True)
            report['gpu_csv'] = completed.stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            report['gpu_unavailable'] = str(exc)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', action='append', required=True)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    print(json.dumps(snapshot(args.stage, gpu=args.gpu), indent=2))
