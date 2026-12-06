#!/usr/bin/env python3
"""Bounded read-only wait for a predecessor and an unused GPU."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--parent', required=True)
p.add_argument('--gpu', required=True, type=int)
p.add_argument('--out', required=True)
p.add_argument('--seconds', type=int, default=7200)
a = p.parse_args()
if not 0 < a.seconds <= 7200:
    raise ValueError('wait cap must be within7200s')
started = time.monotonic()
while time.monotonic()-started < a.seconds:
    status = json.loads((Path(a.parent)/'execution/status.json').read_text())
    if status['status'] in {'completed', 'failed'}:
        memory = int(subprocess.check_output(['nvidia-smi', f'--id={a.gpu}',
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        if memory < 1024:
            atomic_json(a.out, {'status': 'ready', 'parent_status': status['status'],
                'waited_seconds': time.monotonic()-started, 'foreign_jobs_untouched': True})
            break
    time.sleep(15)
else:
    raise TimeoutError('bounded GPU wait expired; no training launched')
