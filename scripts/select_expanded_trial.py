#!/usr/bin/env python3
"""Choose a seed11 trial using complete validation reports and verified receipts."""
import argparse
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.expanded_hpo import load_reports, select_trial
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--stage', required=True)
a = p.parse_args()
root = Path(a.stage)
_, state = verify_receipts(root)
config = json.loads(Path('configs/evaluation/expanded_hpo_v1.json').read_text())
if not {t['name'] for t in config['trials']} <= set(state['completed']):
    raise ValueError('all declared trial jobs must finish before selection')
report = select_trial(config, load_reports(root, config))
atomic_json(root/'selection.json', report)
print(json.dumps(report, indent=2))
