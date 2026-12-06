"""Default recipe equivalence, resume identity and validation-only HPO selection."""
import copy
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.errors import MinimolError
from minimol.evaluation.expanded_hpo import select_trial, validate_study
from minimol.models.reg_gated import GatedReg
from minimol.training.checkpoint import save_checkpoint
from minimol.training.reg_expanded_engine import train_expanded
from minimol.training.reg_expanded_tuning import ExpandedHyperparameters, train_tuned_expanded


def fixture(tmp_path):
    rng = np.random.default_rng(11)
    data = {'codes': rng.integers(0, 4, (6, 32), dtype=np.uint8), 'lengths': np.full(6, 32),
        'y': rng.normal(size=(6, 3)), 'mask': np.ones((6, 3), dtype=bool),
        **{k: np.array([str(i) for i in range(6)]) for k in ['sequence_hash', 'group_id', 'locus_group']}}
    scaler = LabelScaler().fit(data['y'], data['mask'])
    init = tmp_path/'init.pt'
    save_checkpoint(init, GatedReg(), None, {'model_family': 'gated_full_author_v1',
        'data_sha256': 'fixture', 'test_labels_used': False, 'scaler': scaler.state_dict()})
    return {'train': data, 'validation': data}, {'data_sha256': 'fixture'}, init


def test_default_configuration_matches_frozen_engine(tmp_path):
    torch.set_num_threads(2)
    data, manifest, init = fixture(tmp_path)
    kw = dict(initialization=init, provenance={'fixture': 'same'})
    train_expanded(data, manifest, tmp_path/'historical', epochs=2, batch_size=3, **kw)
    hp = ExpandedHyperparameters(epochs=2, batch_size=3)
    train_tuned_expanded(data, manifest, tmp_path/'parameterized', hyperparameters=hp, reference_mae=.409, **kw)
    a = torch.load(tmp_path/'historical/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'parameterized/checkpoint_last.pt', weights_only=False)
    for key, value in a['model_state'].items():
        torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)


def test_changed_ema_cannot_resume_same_trial(tmp_path):
    torch.set_num_threads(2)
    data, manifest, init = fixture(tmp_path)
    hp = ExpandedHyperparameters(epochs=2, batch_size=3)
    kw = dict(initialization=init, provenance={'fixture': 'same'}, reference_mae=.409)
    train_tuned_expanded(data, manifest, tmp_path/'trial', hyperparameters=hp, stop_after_epochs=1, **kw)
    with pytest.raises(MinimolError, match='source_hashes'):
        train_tuned_expanded(data, manifest, tmp_path/'trial', hyperparameters=replace(hp, ema_decay=.99), resume=True, **kw)
    with pytest.raises(ValueError):
        ExpandedHyperparameters(ema_decay=1.).validate()


def study_reports():
    config = json.loads(Path('configs/evaluation/expanded_hpo_v1.json').read_text())
    reports = {}
    for i, trial in enumerate(config['trials']):
        reports[trial['name']] = {'status': 'completed', 'param_count': 1762671,
            'hyperparameters': config['base'] | trial['changes'], 'best_validation_mae': [.406, .408, .410][i],
            'data_sha256': 'data', 'initialization_sha256': 'init', 'training_rows': 627661,
            'validation_rows': 58811, 'test_labels_used': False}
    return config, reports


def test_study_is_one_factor_and_selection_does_not_use_test():
    config, reports = study_reports()
    result = select_trial(config, reports)
    assert result['winner'] == 'backbone_lr' and result['status'] == 'PASS'
    invalid = copy.deepcopy(config)
    invalid['trials'][0]['changes']['weight_decay'] = .001
    with pytest.raises(ValueError):
        validate_study(invalid)
    reports['backbone_lr']['test_mae'] = .1
    with pytest.raises(ValueError, match='test outcomes'):
        select_trial(config, reports)
    reports['backbone_lr'].pop('test_mae')
    reports['ema']['data_sha256'] = 'other'
    with pytest.raises(ValueError, match='share data'):
        select_trial(config, reports)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts')/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_second_seed_failure_blocks_candidate_and_test(tmp_path, monkeypatch):
    config, reports = study_reports()
    selection = select_trial(config, reports)
    winner = reports[selection['winner']]
    (tmp_path/'trials/backbone_lr').mkdir(parents=True)
    (tmp_path/'trials/backbone_lr/training_result.json').write_text(json.dumps(winner))
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    (tmp_path/'confirmation').mkdir()
    confirm = winner | {'hyperparameters': winner['hyperparameters'] | {'seed': 23}, 'best_validation_mae': .409}
    (tmp_path/'confirmation/training_result.json').write_text(json.dumps(confirm))
    module = load_script('gate_expanded_hpo')
    monkeypatch.setattr(module, 'verify_receipts', lambda _: (None, {'completed': {'selection': {}, 'confirmation': {}}}))
    assert module.gate(tmp_path)['promotion'] == 'NO_GO'
    assert not (tmp_path/'run/candidate.pt').exists()
    evaluation = load_script('evaluate_expanded_hpo')
    monkeypatch.setattr(evaluation, 'verify_receipts', lambda _: (None, {'completed': {'final_gate': {}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('no test data read allowed')
    monkeypatch.setattr(evaluation, 'load_public_frame', forbidden)
    assert evaluation.evaluate(tmp_path)['test_opened'] is False


def test_success_copies_fixed_seed11_not_confirmation_weights(tmp_path, monkeypatch):
    from minimol.tracking import sha256_file
    config, reports = study_reports()
    selection = select_trial(config, reports)
    winner_dir = tmp_path/'trials/backbone_lr'
    winner_dir.mkdir(parents=True)
    (winner_dir/'trial_ema.pt').write_bytes(b'fixed_seed11_weights')
    winner = reports['backbone_lr'] | {'trial_checkpoint_sha256': sha256_file(winner_dir/'trial_ema.pt')}
    (winner_dir/'training_result.json').write_text(json.dumps(winner))
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    confirmation = tmp_path/'confirmation'
    confirmation.mkdir()
    (confirmation/'trial_ema.pt').write_bytes(b'different_seed23_weights')
    report = winner | {'hyperparameters': winner['hyperparameters'] | {'seed': 23},
        'best_validation_mae': .405, 'trial_checkpoint_sha256': sha256_file(confirmation/'trial_ema.pt')}
    (confirmation/'training_result.json').write_text(json.dumps(report))
    gate = load_script('gate_expanded_hpo')
    monkeypatch.setattr(gate, 'verify_receipts', lambda _: (None, {'completed': {'selection': {}, 'confirmation': {}}}))
    assert gate.gate(tmp_path)['promotion'] == 'PASS'
    assert (tmp_path/'run/candidate.pt').read_bytes() == b'fixed_seed11_weights'
