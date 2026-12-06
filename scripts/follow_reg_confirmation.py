#!/usr/bin/env python3
"""Quiet bounded dependency: freeze/evaluate once, only after passing confirmation."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def admission(config, status, report, *, now=None):
    if (time.time() if now is None else now) >= config['deadline_unix']:
        return 'deadline_reached'
    if status['status'] == 'failed':
        return 'confirmation_failed'
    if status['status'] != 'completed':
        return 'waiting_for_confirmation'
    if 'report' not in status.get('completed', {}) or report is None:
        return 'incomplete_confirmation'
    if report.get('development_decision') != 'PASS_FOR_INDEPENDENT_EVALUATION' or report.get('selected_recipe') not in {'distribution', 'positional'}:
        return 'quality_no_go'
    spent = status['elapsed_seconds']+config['prior_charged_seconds']
    if not math.isfinite(spent) or config['original_cap_seconds']-spent < config['maximum_work_seconds']:
        return 'insufficient_original_budget'
    return 'ready'


def foreign_gpu_processes(gpu):
    uuid = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=5).strip()
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True, timeout=5)
    return [int(pid.strip()) for line in output.splitlines() if ',' in line
            for identity, pid in [line.split(',', 1)] if identity.strip() == uuid]


def run(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    root, stage = config_path.parent, Path(config['stage'])
    report_path = root/'status.json'
    immutable = digest(config_path)
    if not 0 < config['maximum_work_seconds'] <= 1800 or config['original_cap_seconds'] != 28800:
        raise ValueError('independent follow-up budget invalid')
    with (root/'follower.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if digest(config_path) != immutable or any(digest(p) != h for p, h in config['input_hashes'].items()):
                save(report_path, {'status': 'frozen_inputs_changed', 'test_labels_opened_by_follower': False})
                return
            state = json.loads((stage/'execution/status.json').read_text())
            file = stage/'confirmation.json'
            report = json.loads(file.read_text()) if file.exists() else None
            status = admission(config, state, report)
            save(report_path, {'status': status, 'observed_unix': time.time(), 'test_labels_opened_by_follower': False})
            if status != 'waiting_for_confirmation':
                break
            time.sleep(min(30, max(.01, config['deadline_unix']-time.time())))
        if status != 'ready':
            return
        started = time.monotonic()
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(config['gpu']),
               'PYTHONPATH': str(Path.cwd()/'src'), 'OMP_NUM_THREADS': '2'}
        protocol = root/'protocol.json'
        with (root/'work.log').open('x') as stream:
            def execute(argv):
                remaining = min(config['maximum_work_seconds']-(time.monotonic()-started), config['deadline_unix']-time.time())
                if remaining <= 0:
                    raise TimeoutError('independent evaluation budget exhausted')
                process = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True, env=env)
                try:
                    code = process.wait(timeout=remaining)
                    if code:
                        raise subprocess.CalledProcessError(code, argv)
                except BaseException:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
            try:
                execute([sys.executable, 'scripts/freeze_reg_evaluation.py', '--stage', str(stage),
                    '--data', config['data'], '--out', str(protocol)])
                wait_deadline = min(time.monotonic()+300, started+config['maximum_work_seconds'],
                                    time.monotonic()+max(0, config['deadline_unix']-time.time()))
                while foreign_gpu_processes(config['gpu']):
                    if time.monotonic() >= wait_deadline:
                        raise TimeoutError('GPU occupied; frozen test protocol not opened')
                    save(report_path, {'status': 'waiting_for_free_gpu_after_freeze', 'observed_unix': time.time()})
                    time.sleep(min(20, max(.01, wait_deadline-time.monotonic())))
                execute([sys.executable, 'scripts/evaluate_reg_independent.py', '--protocol', str(protocol),
                    '--out', str(root/'evaluation'), '--device', 'cuda:0'])
                save(report_path, {'status': 'completed', 'elapsed_seconds': time.monotonic()-started,
                    'result': str(root/'evaluation/result.json'), 'release_decision': 'NOT_READY'})
            except Exception as exc:
                save(report_path, {'status': 'failed', 'error': repr(exc), 'elapsed_seconds': time.monotonic()-started,
                    'test_access_record': str(protocol.with_suffix('.opened.json')), 'no_automatic_retry': True})
                raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    run(p.parse_args().config)
