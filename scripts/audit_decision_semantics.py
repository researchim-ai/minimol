#!/usr/bin/env python3
"""Bounded semantic consistency audit for a local saved adapter."""
import argparse

from minimol.decision_lora import fingerprint, load_records
from minimol.decision_runtime import DecisionModel
from minimol.evaluation.decision_semantics import audit_semantics
from minimol.training.decision_workflow import atomic_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',required=True)
p.add_argument('--data',required=True)
p.add_argument('--out',required=True)
p.add_argument('--device',default='cpu')
p.add_argument('--groups',type=int,default=32)
args=p.parse_args()
model=DecisionModel.load(args.run,device=args.device)
result=audit_semantics(load_records(args.data),model.predict,groups=args.groups)
result.update(data_sha256=fingerprint(args.data),model_version=model.model_version)
atomic_json(args.out,result)
