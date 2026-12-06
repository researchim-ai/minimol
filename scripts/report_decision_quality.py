#!/usr/bin/env python3
"""Read-only report and optional bounded watcher for a running Decision stage."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from minimol.decision_lora import fingerprint
from minimol.evaluation.decision_readiness import QualityPolicy, readiness
from minimol.training.decision_workflow import atomic_json


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError,ValueError):
        return None


def render(report):
    lines=['# Decision quality report','',f"Development: **{report['development_decision']}**.",
           f"Release: **{report['release_decision']}**.",'',
           'This report does not open test labels. Missing evidence never counts as a pass.','']
    workflow=report.get('workflow') or {}
    lines += [f"Workflow: {workflow.get('status','unknown')}; current job: {workflow.get('current_job','unknown')}.",'']
    for name,value in report['gates'].items():
        lines.append(f"- **{name}: {value['status']}** — {value['reason']}")
    lines += ['', 'Policy thresholds must be frozen before confirmation; diagnostic reports do not retroactively validate a pilot.','']
    return '\n'.join(lines)


def inspect(stage,policy,seed_runs,seed_reports,release_evidence,baseline_reports=None):
    value=readiness(stage,policy=policy,seed_runs=seed_runs,seed_reports=seed_reports,baseline_reports=baseline_reports,release_evidence=release_evidence)
    value['observed_unix']=time.time()
    value['workflow']=read(stage/'execution/status.json')
    log=stage/'execution/train.log'
    if log.is_file():
        with log.open('rb') as handle:
            handle.seek(max(0,log.stat().st_size-65536))
            text=handle.read().decode(errors='replace')
        matches=re.findall(r'(\d+)/(\d+)\s*\[([^\]]+)\]',text)
        if matches:
            total=max(int(m[1]) for m in matches)
            last=[m for m in matches if int(m[1])==total][-1]
            value['last_log_progress']={'step':int(last[0]),'total':total,'text':last[2],
                                       'scope':'log-tail observation; workflow status remains authoritative'}
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True)
    p.add_argument('--policy',default='configs/evaluation/decision_quality.yaml')
    p.add_argument('--out',required=True,help='Report JSON; sibling .md also written')
    p.add_argument('--seed-run',action='append',default=[])
    p.add_argument('--seed-report',action='append',default=[],help='RUN=METRICS_JSON')
    p.add_argument('--release-evidence')
    p.add_argument('--baseline-report',action='append',default=[],help='NAME=METRICS_JSON')
    p.add_argument('--baseline-journal',help='Wait for this independent comparator workflow before post audits')
    p.add_argument('--followup-manifest',help='Pinned source/policy hashes for the background quality pass')
    p.add_argument('--watch',action='store_true')
    p.add_argument('--post-audits',action='store_true',help='After workflow completion, run extended read-only audits')
    p.add_argument('--model-run')
    p.add_argument('--audit-device',default='cuda:0')
    p.add_argument('--audit-groups',type=int,default=128)
    p.add_argument('--audit-timeout',type=float,default=900.)
    p.add_argument('--poll-seconds',type=float,default=30)
    p.add_argument('--max-hours',type=float,default=4.)
    args=p.parse_args()
    if args.poll_seconds<=0 or args.max_hours<=0:
        p.error('watch intervals and budget must be positive')
    if args.post_audits and (not args.model_run or args.audit_groups<1 or args.audit_timeout<=0):
        p.error('post audits need --model-run and positive group/time budgets')
    stage=Path(args.stage)
    policy=QualityPolicy.model_validate(yaml.safe_load(Path(args.policy).read_text()))
    mappings=dict(v.split('=',1) for v in args.seed_report)
    baseline_mappings=dict(v.split('=',1) for v in args.baseline_report)
    evidence=read(args.release_evidence) if args.release_evidence else None
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    lock=None
    if args.watch:
        lock=(out.parent/'watcher.lock').open('a')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another quality watcher owns this report directory') from exc
    started=time.monotonic()
    post_error=None
    followup=read(args.followup_manifest) if args.followup_manifest else None
    if args.followup_manifest and not followup:
        raise ValueError('invalid follow-up manifest')
    while True:
        if followup:
            changed=[name for name,digest in followup['input_hashes'].items() if not Path(name).is_file() or fingerprint(name)!=digest]
            if changed:
                atomic_json(out,{'watcher_status':'inputs_changed','development_decision':'NO_GO',
                    'release_decision':'NOT_READY','changed':changed,'scope':'quality pass stopped; training was not touched'})
                raise ValueError('quality follow-up inputs changed')
        report=inspect(stage,policy,args.seed_run,mappings,evidence,baseline_mappings)
        state=(report.get('workflow') or {}).get('status')
        auxiliary=read(args.baseline_journal) if args.baseline_journal else None
        waiting_baselines=bool(args.baseline_journal and (not auxiliary or auxiliary.get('status') not in {'completed','failed'}))
        report['baseline_workflow']=auxiliary
        deadline=time.monotonic()-started>=args.max_hours*3600
        if state=='completed' and not waiting_baselines and args.post_audits and not deadline:
            for script,name in [('scripts/audit_decision_consistency.py','consistency_extended'),('scripts/audit_decision_semantics.py','semantics')]:
                target=stage/(name+'.json')
                if target.exists():
                    continue
                remaining=args.max_hours*3600-(time.monotonic()-started)
                if remaining<=0:
                    post_error='post audit wall budget exhausted'
                    break
                try:
                    with (out.parent/(name+'.log')).open('w') as log:
                        subprocess.run([sys.executable,script,'--run',args.model_run,'--data',str(stage/'train_dev_cal.jsonl'),
                            '--device',args.audit_device,'--groups',str(args.audit_groups),'--out',str(target)],
                            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(args.audit_timeout,remaining))
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                    post_error=repr(exc)
                    break
            report=inspect(stage,policy,args.seed_run,mappings,evidence,baseline_mappings)
            report['post_audit_error']=post_error
            deadline=time.monotonic()-started>=args.max_hours*3600
        report['policy_sha256']=__import__('hashlib').sha256(policy.model_dump_json().encode()).hexdigest()
        report['watcher_status']='post_audit_failed' if post_error else 'deadline_reached' if deadline else 'finished' if state in {'completed','failed'} and not waiting_baselines else 'watching' if args.watch else 'snapshot'
        atomic_json(out,report)
        text=out.with_suffix('.md')
        temporary=text.with_name(text.name+f'.{os.getpid()}.tmp')
        temporary.write_text(render(report))
        temporary.replace(text)
        if not args.watch or deadline or (state in {'completed','failed'} and not waiting_baselines):
            print(json.dumps({'development':report['development_decision'],'release':report['release_decision'],'watcher_status':report['watcher_status']}))
            return
        time.sleep(min(args.poll_seconds,max(.01,args.max_hours*3600-(time.monotonic()-started))))


if __name__=='__main__':
    main()
