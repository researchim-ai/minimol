#!/usr/bin/env python3
"""Verify all fresh Reg results before applying the biological confirmation gate."""
import argparse
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_biological_confirmation import (
    biological_confirmation,
    read_biological_result,
)
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
root = Path(a.stage)
_, status = verify_receipts(root)
required = {f'seed{s}_{r}' for s in [11, 23, 47] for r in ['huber', 'distribution', 'positional']}
if not required <= set(status['completed']):
    raise ValueError('all fresh seeds and recipes require verified receipts')
results = {s: {r: read_biological_result(root/'runs'/f'seed{s}'/r)
               for r in ['huber', 'distribution', 'positional']} for s in [11, 23, 47]}
atomic_json(a.out, biological_confirmation(results))
