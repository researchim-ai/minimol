#!/usr/bin/env python3
"""Audit exact constraint and ranking failure reasons on saved development outputs."""
import argparse
import json
from pathlib import Path

from minimol.decision_lora import fingerprint, load_records
from minimol.evaluation.composition_failures import audit_choice_failures
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True)
p.add_argument('--predictions', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
if Path(args.out).exists():
    raise ValueError('diagnostic output already exists')
records = load_records(args.data)
if any(r.split == 'test' for r in records):
    raise ValueError('sealed test is outside this audit')
artifact = json.loads(Path(args.predictions).read_text())
if artifact['data_sha256'] != fingerprint(args.data) or artifact['split'] != 'development':
    raise ValueError('prediction data/split identity mismatch')
records = [r for r in records if r.split == 'development']
result = audit_choice_failures(records, artifact['predictions'])
result.update(data_sha256=fingerprint(args.data), predictions_sha256=fingerprint(args.predictions),
              split='development', test_used=False)
atomic_json(args.out, result)
print(json.dumps({k: v for k, v in result.items() if k not in ['errors', 'patterns']}))
