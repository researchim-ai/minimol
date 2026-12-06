#!/usr/bin/env python3
"""Inspect prediction errors and answer-code biases without changing the model."""
import argparse
import json
from pathlib import Path

from minimol.decision_lora import fingerprint, load_records
from minimol.evaluation.decision_errors import diagnose
from minimol.training.decision_workflow import atomic_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',required=True)
p.add_argument('--predictions',required=True)
p.add_argument('--out',required=True)
p.add_argument('--confidence',type=float,default=.9)
p.add_argument('--max-examples',type=int,default=10)
args=p.parse_args()
artifact=json.loads(Path(args.predictions).read_text())
if artifact['data_sha256']!=fingerprint(args.data):
    raise ValueError('prediction data identity mismatch')
records=[r for r in load_records(args.data) if r.split==artifact['split']]
atomic_json(args.out,{'data_sha256':artifact['data_sha256'],'split':artifact['split'],'predictions_sha256':fingerprint(args.predictions),
    'diagnostics':diagnose(records,artifact['predictions'],confidence_cutoff=args.confidence,max_examples=args.max_examples),
    'scope':'diagnostics only; no parameter selection on test'})
