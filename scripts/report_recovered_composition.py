#!/usr/bin/env python3
"""Original prospective composition gates plus interrupted-training provenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from minimol.decision_lora import fingerprint
from minimol.evaluation.composition_quality import composition_snapshot
from minimol.training.decision_observer import observe_stage


def snapshot(stage):
    report = composition_snapshot(stage)
    if report['development_decision'] == 'PENDING':
        return report
    try:
        root = Path(stage)
        manifest = json.loads((root/'recovery.json').read_text())
        receipt = json.loads((root/'training_receipt.json').read_text())
        if receipt['recovery_manifest_sha256'] != fingerprint(root/'recovery.json'):
            raise ValueError('recovery receipt identity changed')
        expected_run = Path(manifest['command'][manifest['command'].index('--out')+1])
        required = {str(expected_run/p) for p in ['status.json', 'run.json', 'resolved_config.json',
                    'training_summary.json', 'adapter/adapter_model.safetensors']}
        if set(receipt['output_hashes']) != required:
            raise ValueError('training metadata receipt incomplete')
        for path, expected in receipt['output_hashes'].items():
            if fingerprint(path) != expected:
                raise ValueError('training metadata changed: '+path)
        elapsed = json.loads((expected_run/'training_summary.json').read_text())['elapsed_seconds']
        if elapsed < manifest['prior_elapsed_seconds'] or receipt['prior_elapsed_seconds'] != manifest['prior_elapsed_seconds']:
            raise ValueError('prior training compute was not retained')
        report['gates']['recovery_provenance'] = {'status': 'PASS',
            'checkpoint_step': manifest['checkpoint_step'], 'prior_elapsed_seconds': manifest['prior_elapsed_seconds']}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report['gates']['recovery_provenance'] = {'status': 'FAIL', 'error': str(exc)}
        report['development_decision'] = 'NO_GO'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    result = observe_stage(args.stage, args.out, snapshot, manifest=args.manifest, watch=args.watch)
    print(result['development_decision'])
