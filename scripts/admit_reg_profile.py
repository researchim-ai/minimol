#!/usr/bin/env python3
"""Admit a fixed Reg confirmation only after its largest recipe fits time/memory."""
import argparse
import json
import math
from pathlib import Path

from minimol.decision_lora import fingerprint
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--profile', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
profile = Path(args.profile)
report = json.loads((profile/'metrics.json').read_text())
status = json.loads((profile/'status.json').read_text())
elapsed = report['elapsed_seconds']
if not (status['status'] == 'completed' and status['epoch_completed'] == 2
        and report['recipe'] == 'positional' and report['epochs_budget'] == 2
        and math.isfinite(elapsed) and 0 < elapsed <= 300
        and 0 < report['cuda_peak_allocated_bytes'] < 20*1024**3
        and report['data_sha256'] and report['source_hashes']):
    raise ValueError('Reg profile failed admission; no confirmation jobs started')
atomic_json(args.out, {'status': 'PASS', 'profile_sha256': fingerprint(profile/'metrics.json'),
                       'profile_elapsed_seconds': elapsed, 'profile_peak_bytes': report['cuda_peak_allocated_bytes'],
                       'conservative_20epoch_estimate_seconds': elapsed*10,
                       'scope': 'Engineering admission only; no quality/release claim'})
