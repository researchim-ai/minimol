#!/usr/bin/env python3
"""Audit compositional train/development/calibration without opening sealed test."""
import argparse

from minimol.data.decision_compositions import audit_compositions
from minimol.decision_lora import fingerprint
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
result = audit_compositions(args.data)
result['data_sha256'] = fingerprint(args.data)
atomic_json(args.out, result)
print({k: result[k] for k in ['status', 'records', 'groups', 'sealed_test_loaded']})
