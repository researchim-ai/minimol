#!/usr/bin/env python3
"""Run/resume a v2 stage without replaying verified completed jobs."""
import argparse
import json

from minimol.training.decision_workflow import run_stage

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--plan',required=True)
p.add_argument('--workspace')
p.add_argument('--resume',action='store_true')
args=p.parse_args()
result=run_stage(args.plan,workspace=args.workspace,resume=args.resume)
print(json.dumps({'status':result['status'],'completed':list(result['completed'])}))
