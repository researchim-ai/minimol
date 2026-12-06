#!/usr/bin/env python3
"""Run a frozen ExpandedReg hyperparameter trial, without any test access."""
import argparse
import hashlib
import json
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_expanded_tuning import ExpandedHyperparameters, train_tuned_expanded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', default='configs/evaluation/expanded_hpo_v1.json')
    p.add_argument('--trial', required=True)
    p.add_argument('--seed', type=int)
    p.add_argument('--selection', help='Frozen seed11 winner, required for confirmation')
    p.add_argument('--out', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-epochs', type=int)
    a = p.parse_args()
    study = json.loads(Path(a.study).read_text())
    name = a.trial
    if name == 'confirmation':
        if a.selection is None:
            raise ValueError('confirmation requires frozen selection file')
        selected = json.loads(Path(a.selection).read_text())
        if selected['status'] != 'PASS':
            Path(a.out).mkdir(parents=True, exist_ok=True)
            from minimol.training.decision_workflow import atomic_json
            atomic_json(Path(a.out)/'training_result.json', {'status': 'NOT_RUN', 'reason': 'no validation-qualified trial'})
            return
        name = selected['winner']
    candidates = {t['name']: t for t in study['trials']}
    if name not in candidates:
        raise ValueError('unregistered trial')
    config = study['base'] | candidates[name]['changes']
    if a.trial == 'confirmation':
        if a.seed is not None and a.seed != study['confirmation_seed']:
            raise ValueError('confirmation seed differs from frozen study')
        config['seed'] = study['confirmation_seed']
    elif a.seed is not None:
        config['seed'] = a.seed
    hp = ExpandedHyperparameters(**config).validate()
    manifest, arrays = load_author_cache('data/processed/malinois_full_author_v1')
    files = [a.study, 'scripts/train_expanded_trial.py', 'src/minimol/training/reg_expanded_tuning.py',
             'src/minimol/models/reg_expanded.py']
    if a.selection:
        files.append(a.selection)
    completed = Path(a.out)/'training_result.json'
    if completed.exists():
        report = json.loads(completed.read_text())
        expected_sources = {f: sha256_file(f) for f in files} | {
            'initial_checkpoint': sha256_file(study['initialization']),
            'hyperparameters': hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}
        import torch
        exported = Path(a.out)/'trial_ema.pt'
        if (report['hyperparameters'] != config or report['data_sha256'] != manifest['data_sha256']
                or sha256_file(exported) != report['trial_checkpoint_sha256']
                or torch.load(exported, map_location='cpu', weights_only=False)['metadata']['source_hashes'] != expected_sources):
            raise ValueError('completed trial cannot be reused with changed identity')
        print(json.dumps(report, indent=2))
        return
    resume = a.resume or (Path(a.out)/'checkpoint_last.pt').exists()
    result = train_tuned_expanded(arrays, manifest, a.out, initialization=study['initialization'],
        provenance={f: sha256_file(f) for f in files}, hyperparameters=hp,
        reference_mae=study['reference_validation_mae'], stop_after_epochs=a.stop_after_epochs, resume=resume)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
