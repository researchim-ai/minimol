#!/usr/bin/env python3
"""Resume an interrupted immutable runner, charging the recorded prior attempt."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from minimol.decision_lora import fingerprint
from minimol.training.decision_workflow import atomic_json


def validate_recovery(manifest, command):
    if command != manifest['command']:
        raise ValueError('recovery command changed')
    if '--resume' not in command or '--max-gpu-hours' not in command:
        raise ValueError('checkpoint and cumulative training budget required')
    elapsed = manifest['prior_elapsed_seconds']
    if not 0 < elapsed < float(command[command.index('--max-gpu-hours')+1])*3600:
        raise ValueError('prior training charge is invalid or exhausted')
    for path, expected in manifest['resume_input_hashes'].items():
        if fingerprint(path) != expected:
            raise ValueError('resume input changed: '+path)
    run = Path(command[command.index('--out')+1])
    state = json.loads((run/'status.json').read_text())
    if state.get('status') == 'completed' or (run/'training_summary.json').exists():
        raise ValueError('completed training cannot be replayed')
    return run, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recovery-manifest', required=True)
    args, command = parser.parse_known_args()
    manifest = json.loads(Path(args.recovery_manifest).read_text())
    run, elapsed = validate_recovery(manifest, command)
    # Old runner lacked periodic elapsed persistence. A terminal coordinator receipt
    # bounds actual prior work; idle time since interruption is not training time.
    atomic_json(run/'status.json', {'status': 'failed', 'elapsed_seconds': elapsed,
        'recovery_manifest': args.recovery_manifest,
        'reason': 'interrupted training; prior coordinator wall time conservatively charged'})
    subprocess.run(command, check=True)
    files = [run/name for name in ['status.json', 'run.json', 'resolved_config.json',
                                   'training_summary.json', 'adapter/adapter_model.safetensors']]
    atomic_json(manifest['training_receipt'], {'prior_elapsed_seconds': elapsed,
        'recovery_manifest_sha256': fingerprint(args.recovery_manifest),
        'output_hashes': {str(p): fingerprint(p) for p in files}})


if __name__ == '__main__':
    main()
