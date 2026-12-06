#!/usr/bin/env python3
"""Execute a frozen local training/evaluation stage and keep an atomic job journal."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from minimol.decision_lora import fingerprint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text())
    for path,digest in plan['input_hashes'].items():
        if fingerprint(path)!=digest:
            raise ValueError('frozen stage input changed: '+path)
    out=Path(plan['journal_dir'])
    out.mkdir(parents=True,exist_ok=True)
    status={'plan_sha256':fingerprint(args.plan),'started_unix':time.time(),'status':'running','completed':[]}
    def save():
        temporary=out/'status.tmp'
        temporary.write_text(json.dumps(status,indent=2)+'\n')
        temporary.replace(out/'status.json')
    environment={**os.environ,'CUDA_VISIBLE_DEVICES':str(plan['gpu']), 'PYTHONPATH':'src','OMP_NUM_THREADS':'2','HF_HUB_DISABLE_TELEMETRY':'1'}
    save()
    for job in plan['jobs']:
        status['current_job']=job['name']
        save()
        try:
            with (out/(job['name']+'.log')).open('w') as log:
                subprocess.run([sys.executable,*job['argv']],env=environment,stdout=log,stderr=subprocess.STDOUT,
                               check=True,timeout=job['timeout_seconds'])
        except BaseException as error:
            status.update(status='failed',error=repr(error),finished_unix=time.time())
            save()
            raise
        status['completed'].append(job['name'])
    status.update(status='completed',finished_unix=time.time())
    save()


if __name__=='__main__':
    main()
