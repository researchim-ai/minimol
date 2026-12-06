#!/usr/bin/env python3
"""Independent read-only audit of a selected train/dev/cal benchmark file."""
import argparse
import json

from minimol.data.decision_integrity import audit_dataset
from minimol.decision_lora import fingerprint
from minimol.training.decision_workflow import atomic_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',required=True)
p.add_argument('--out',required=True)
args=p.parse_args()
result=audit_dataset(args.data)
result['data_sha256']=fingerprint(args.data)
atomic_json(args.out,result)
print(json.dumps({'status':result['status'],'records':result['records'],'groups':result['groups']}))
if result['status']=='FAIL':
    raise SystemExit(1)
