"""Select on complete validation only, with seed11 fixed before confirmation/test."""
import json
import math
from pathlib import Path


def validate_study(config):
    base = config['base']
    names = set()
    if len(config['trials']) != 3:
        raise ValueError('this study must contain exactly three registered trials')
    if config['gpu'] != '0' or not 0 < config['max_wall_seconds'] <= 14400:
        raise ValueError('study is bounded to GPU0 and four hours')
    for trial in config['trials']:
        if trial['name'] in names or len(trial['changes']) != 1:
            raise ValueError('unique one-factor trials required')
        names.add(trial['name'])
        key = next(iter(trial['changes']))
        if key not in {'inherited_lr_multiplier', 'weight_decay', 'ema_decay'} or trial['changes'][key] == base[key]:
            raise ValueError('one genuine registered hyperparameter change required')
    if base['seed'] != 11 or config['confirmation_seed'] == 11:
        raise ValueError('seed11 selection and distinct confirmation seed required')
    return config


def select_trial(config, reports):
    validate_study(config)
    expected = {t['name'] for t in config['trials']}
    if set(reports) != expected:
        raise ValueError('all predeclared trial results required')
    for name, r in reports.items():
        trial = next(t for t in config['trials'] if t['name'] == name)
        hp = config['base'] | trial['changes']
        if any(k in r for k in ['test', 'test_mae', 'test_brier']) or r.get('test_labels_used') is not False:
            raise ValueError('selection cannot consume test outcomes')
        if r['training_rows'] != 627661 or r['validation_rows'] != 58811:
            raise ValueError('full public train/validation required')
        if not math.isfinite(r['best_validation_mae']) or r['best_validation_mae'] <= 0:
            raise ValueError('finite positive validation scores required')
        if r['status'] != 'completed' or r['hyperparameters'] != hp or r['param_count'] != 1762671:
            raise ValueError('trial identity or completion mismatch')
    if len({r['data_sha256'] for r in reports.values()}) != 1 or len({r['initialization_sha256'] for r in reports.values()}) != 1:
        raise ValueError('all trials must share data and initialization')
    winner = min(sorted(reports), key=lambda k: reports[k]['best_validation_mae'])
    mae = reports[winner]['best_validation_mae']
    threshold = config['reference_validation_mae']*(1-config['minimum_validation_gain'])
    return {'status': 'PASS' if mae <= threshold else 'NO_GO', 'winner': winner,
        'seed11_validation_mae': mae, 'reference_validation_mae': config['reference_validation_mae'],
        'threshold': threshold, 'test_read': False, 'selection_seed': 11,
        'scope': 'three prespecified one-factor trials versus historical seed11 control'}


def load_reports(root, config):
    return {t['name']: json.loads((Path(root)/'trials'/t['name']/'training_result.json').read_text())
            for t in config['trials']}
