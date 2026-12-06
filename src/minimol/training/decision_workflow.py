"""Resumable stage coordination with immutable inputs and verified output receipts.

This version is separate from the running v1 coordinator; it never edits that job.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from minimol.decision_lora import canonical, fingerprint


class StageJob(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    name: str = Field(pattern=r'^[a-zA-Z0-9_-]+$')
    argv: list[str] = Field(min_length=1)
    timeout_seconds: float = Field(gt=0)
    expected_outputs: list[str] = Field(min_length=1)


class StagePlan(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    version: int = 2
    gpu: str = Field(default='', pattern=r'^(?:[0-9]+(?:,[0-9]+)*)?$')
    journal_dir: str
    input_hashes: dict[str, str] = Field(min_length=1)
    max_wall_seconds: float = Field(gt=0)
    jobs: list[StageJob] = Field(min_length=1)

    @model_validator(mode='after')
    def unique_jobs(self):
        if self.version != 2:
            raise ValueError('this coordinator requires a version 2 plan')
        if len({j.name for j in self.jobs}) != len(self.jobs):
            raise ValueError('job names must be unique')
        outputs = [p for j in self.jobs for p in j.expected_outputs]
        if len(set(outputs)) != len(outputs) or set(outputs)&set(self.input_hashes):
            raise ValueError('outputs must be unique and cannot overwrite frozen inputs')
        for digest in self.input_hashes.values():
            if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('expected SHA256 digests')
        return self


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as handle:
        handle.write(json.dumps(value, indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _path(root, value):
    path = (root/value).resolve()
    if not path.is_relative_to(root):
        raise ValueError('stage paths must remain inside the workspace')
    return path


def _start_token(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return stat[19] if stat[0] != 'Z' else None
    except (OSError, IndexError):
        return None


def run_stage(plan_path, *, workspace=None, resume=False):
    root = Path(workspace or Path.cwd()).resolve()
    plan_path = Path(plan_path).resolve()
    plan = StagePlan.model_validate_json(plan_path.read_text())
    digest = fingerprint(plan_path)
    journal = _path(root, plan.journal_dir)
    journal.mkdir(parents=True, exist_ok=True)
    status_path = journal/'status.json'
    with (journal/'coordinator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another coordinator owns this stage') from exc
        if status_path.exists():
            if not resume:
                raise ValueError('stage already exists; use --resume with the same plan')
            status = json.loads(status_path.read_text())
            if status['plan_sha256'] != digest:
                raise ValueError('resume plan changed; use a new stage directory')
            child = status.get('child')
            if child and _start_token(child['pid']) == child['start_token']:
                raise ValueError('previous stage child is still alive; refusing duplicate execution')
        else:
            if resume:
                raise ValueError('no previous journal to resume')
            status = {'plan_sha256':digest, 'status':'running', 'completed':{}, 'attempts':[],
                      'elapsed_seconds':0., 'started_unix':time.time()}
        if resume and status.get('status') == 'running' and status.get('attempts'):
            # A coordinator killed without cleanup cannot reset already spent budgets.
            last = status['attempts'][-1]
            declared = next((j for j in plan.jobs if j.name == last['job']),None)
            if declared and last.get('return_code') is None:
                charged = min(declared.timeout_seconds,max(last['elapsed_seconds'],time.time()-last['started_unix']))
                status['elapsed_seconds'] += charged-last['elapsed_seconds']
                last['elapsed_seconds'] = charged
                last['recovery_note'] = 'conservative elapsed charge after unclean coordinator exit'
        started = time.monotonic()
        previous_elapsed = status['elapsed_seconds']
        status.update(status='running', coordinator_pid=os.getpid(), child=None)

        def save():
            status['elapsed_seconds'] = previous_elapsed+time.monotonic()-started
            atomic_json(status_path,status)

        def verify_inputs():
            if fingerprint(plan_path) != digest:
                raise ValueError('stage plan changed during execution')
            for name, expected in plan.input_hashes.items():
                path = _path(root,name)
                if not path.is_file() or fingerprint(path)!=expected:
                    raise ValueError('frozen input changed: '+name)

        def terminate(process):
            running = process.poll() is None
            try:
                os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:
                return
            if running:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            # Reap orphan workers left in this job's process group, even if the leader exited.
            try:
                os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            if running:
                process.wait(timeout=5)

        old_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(InterruptedError('stage terminated')))
        try:
            verify_inputs()
            declared = {job.name:job for job in plan.jobs}
            for name, receipt in status['completed'].items():
                if name not in declared or receipt.get('argv_sha256') != hashlib.sha256(canonical(declared[name].argv).encode()).hexdigest():
                    raise ValueError('completed command receipt mismatch: '+name)
                if set(receipt['output_hashes']) != set(declared[name].expected_outputs):
                    raise ValueError('incomplete output receipt: '+name)
                for output, expected in receipt['output_hashes'].items():
                    path = _path(root,output)
                    if not path.is_file() or fingerprint(path)!=expected:
                        raise ValueError('completed artifact changed: '+name+': '+output)
            for job in plan.jobs:
                if job.name in status['completed']:
                    continue
                verify_inputs()  # Detect changes during long training, before dependent evaluation.
                for output in job.expected_outputs:
                    if _path(root,output).exists():
                        raise ValueError('unreceipted output exists; inspect/quarantine it before retry: '+output)
                spent = sum(a['elapsed_seconds'] for a in status['attempts'] if a['job']==job.name)
                remaining = min(job.timeout_seconds-spent,plan.max_wall_seconds-(previous_elapsed+time.monotonic()-started))
                if remaining <= 0:
                    raise TimeoutError('cumulative stage/job budget exhausted')
                attempt = {'job':job.name,'started_unix':time.time(),'elapsed_seconds':0.,'return_code':None}
                status['attempts'].append(attempt)
                status['current_job']=job.name
                save()
                tick = time.monotonic()
                process = None
                try:
                    with (journal/f'{job.name}.attempt{len(status["attempts"])}.log').open('w') as output:
                        process = subprocess.Popen(job.argv,cwd=root,stdin=subprocess.DEVNULL,stdout=output,
                            stderr=subprocess.STDOUT,start_new_session=True,
                            env={**os.environ,'CUDA_VISIBLE_DEVICES':plan.gpu,'PYTHONPATH':str(root/'src'),
                                 'OMP_NUM_THREADS':'2','HF_HUB_DISABLE_TELEMETRY':'1'})
                        status['child']={'pid':process.pid,'start_token':_start_token(process.pid)}
                        save()
                        attempt['return_code']=process.wait(timeout=remaining)
                        if attempt['return_code']!=0:
                            raise subprocess.CalledProcessError(attempt['return_code'],job.argv)
                finally:
                    if process is not None:
                        terminate(process)
                    attempt['elapsed_seconds']=time.monotonic()-tick
                    status['child']=None
                    save()
                hashes={}
                for output in job.expected_outputs:
                    path=_path(root,output)
                    if not path.is_file():
                        raise ValueError('job did not create required artifact: '+output)
                    if path.suffix=='.json':
                        json.loads(path.read_text())
                    hashes[output]=fingerprint(path)
                status['completed'][job.name]={'output_hashes':hashes,
                    'argv_sha256':hashlib.sha256(canonical(job.argv).encode()).hexdigest(),'finished_unix':time.time()}
                save()
            status.update(status='completed',current_job=None,finished_unix=time.time())
            save()
            return status
        except BaseException as exc:
            status.update(status='failed',error=repr(exc),finished_unix=time.time())
            save()
            raise
        finally:
            signal.signal(signal.SIGTERM,old_handler)
