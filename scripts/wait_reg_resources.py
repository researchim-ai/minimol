#!/usr/bin/env python3
"""One bounded, quiet retry of a resource-rejected Reg stage; standard library only."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def condition(config, *, now=None, available_kib=None):
    if digest(config['plan']) != config['plan_sha256']:
        return 'inputs_changed'
    if (time.time() if now is None else now) >= config['deadline_unix']:
        return 'deadline_reached'
    if available_kib is None:
        available_kib = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))
    try:
        after = json.loads(Path(config['after_status']).read_text())
    except (OSError, ValueError):
        return 'waiting_for_after_stage'
    if after.get('status') not in {'completed', 'failed'}:
        return 'waiting_for_after_stage'
    if available_kib < config['minimum_available_gib']*1024**2:
        return 'waiting_for_memory'
    return 'ready'


def wait(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    source_digest = digest(__file__)
    duration = config['deadline_unix']-config['created_unix']
    if (config.get('source_sha256') != source_digest or not math.isfinite(duration)
            or not 0 < duration <= 3*3600 or config['minimum_available_gib'] < 10
            or config.get('maximum_resume_launches') != 1):
        raise ValueError('resource manifest source, deadline or launch bound is invalid')
    config_digest = digest(config_path)
    root = config_path.parent
    report_path = root/'resource_status.json'
    with (root/'resource_waiter.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if digest(config_path) != config_digest or digest(__file__) != source_digest:
                status = 'inputs_changed'
            else:
                status = condition(config)
            if status == 'ready':
                journal = Path(config['stage_status'])
                if digest(journal) != config['stage_status_sha256']:
                    status = 'stage_changed_no_duplicate_launch'
                else:
                    # Exclusive log creation prevents ambiguous duplicate launches after a crash.
                    with (root/'resource_resume.log').open('x') as stream:
                        process = subprocess.Popen([sys.executable, 'scripts/run_decision_stage_v2.py',
                            '--plan', config['plan'], '--resume'], stdin=subprocess.DEVNULL,
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, 'PYTHONPATH': str(Path.cwd()/'src')})
                    token = Path(f'/proc/{process.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
                    atomic(report_path, {'status': 'launched_once', 'pid': process.pid,
                        'start_token': token, 'launched_unix': time.time(), 'plan_sha256': config['plan_sha256']})
                    return
            atomic(report_path, {'status': status, 'observed_unix': time.time(),
                                  'deadline_unix': config['deadline_unix'], 'no_training_started_by_waiter': True})
            if not status.startswith('waiting_'):
                return
            time.sleep(min(30., max(.01, config['deadline_unix']-time.time())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    wait(parser.parse_args().config)
