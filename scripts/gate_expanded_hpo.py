#!/usr/bin/env python3
"""Freeze a single seed11 candidate only after an independent-seed validation check."""
import argparse
import json
import shutil
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def gate(root):
    root = Path(root)
    _, state = verify_receipts(root)
    if not {'selection', 'confirmation'} <= set(state['completed']):
        raise ValueError('selection and confirmation receipts required')
    selection = json.loads((root/'selection.json').read_text())
    confirm = json.loads((root/'confirmation/training_result.json').read_text())
    config = json.loads(Path('configs/evaluation/expanded_hpo_v1.json').read_text())
    passed = selection['status'] == 'PASS' and confirm['status'] == 'completed'
    winner = root/'trials'/selection['winner']
    selected = json.loads((winner/'training_result.json').read_text())
    if passed:
        expected = selected['hyperparameters'] | {'seed': config['confirmation_seed']}
        if (confirm['hyperparameters'] != expected or confirm['data_sha256'] != selected['data_sha256']
                or confirm['initialization_sha256'] != selected['initialization_sha256']):
            raise ValueError('confirmation must repeat winner configuration with the second seed only')
        passed = confirm['best_validation_mae'] <= selection['threshold']
    out = root/'run'
    out.mkdir(exist_ok=False)
    report = {'promotion': 'PASS' if passed else 'NO_GO', 'selection': selection,
        'confirmation': confirm, 'test_used_for_selection': False,
        'reason': 'both seeds exceed fixed validation threshold' if passed else 'validation gain not corroborated',
        'scope': 'seed11 winner fixed before confirmation; historical control only, no paired baseline seed23'}
    if passed:
        if sha256_file(root/'confirmation/trial_ema.pt') != confirm['trial_checkpoint_sha256']:
            raise ValueError('confirmation weights changed')
        source = winner/'trial_ema.pt'
        if sha256_file(source) != selected['trial_checkpoint_sha256']:
            raise ValueError('selected weights changed')
        shutil.copy2(source, out/'candidate.pt')
        report['candidate_sha256'] = sha256_file(out/'candidate.pt')
    atomic_json(out/'training_result.json', report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True)
    print(json.dumps(gate(p.parse_args().stage), indent=2))
