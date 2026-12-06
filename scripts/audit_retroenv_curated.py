#!/usr/bin/env python3
"""Public-only audit; evaluation targets used for identity checks, never fitting."""
import json
from pathlib import Path

from minimol.data.retroenv import audit_public
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def main():
    config = json.loads(Path('configs/data/retroenv_curated_v1.json').read_text())
    root = Path('data/raw/retroenv_curated_v1')
    out = Path('artifacts/retroenv_public_audit_v1/report.json')
    if out.exists():
        raise ValueError('preserve previous audit')
    for name,info in config['files'].items():
        if (root/name).stat().st_size!=info['bytes'] or sha256_file(root/name)!=info['sha256']:
            raise ValueError('pinned source changed: '+name)
    report = audit_public(root,config)
    report['input_hashes'] = {str(root/name):info['sha256'] for name,info in config['files'].items()}
    atomic_json(out,report)
    print(json.dumps({k:report[k] for k in ['status','splits','failures','warnings','training_ready']}))


if __name__ == '__main__':
    main()
