"""Invariants for measured effects, blinded selection and exact training continuation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from minimol.evaluation.reg_edit_decisions import (
    calibrate_residual_scale,
    evaluate_edits,
    select_panel,
)
from minimol.evaluation.reg_query_replay import MeasuredPool, replay_selection
from minimol.models.reg_edit import EditRegressor
from minimol.training.reg_context_engine import ContextDataset, context_statistics
from minimol.training.reg_edit_engine import (
    EditSchedule,
    edit_loader,
    effect_scales,
    encode,
    train_edits,
)


def toy():
    rows = []
    for split, ref in [('train', 'A'), ('validation', 'B'), ('test', 'C')]:
        sequence = 'ACGT'*12
        for i in range(8):
            pos = i*2
            alt = (pos+1) % 4
            rows.append(dict(variant_id=f'{ref}:{i}', reference_id=ref, family=ref, context='c',
                context_id=0, split=split, reference_sequence=sequence, position_zero_based=pos,
                alt_index=alt, delta=(i-4)/10, p_value=.01))
    replay = pd.DataFrame([dict(sequence='ACGT'*50, context_id=0, activity=i/10, split='train') for i in range(10)])
    manifest = dict(contexts=['c'], activity_contexts=['a'], variants_sha256='toy', replay_sha256='replay')
    return pd.DataFrame(rows), replay, manifest


def test_map_features_identity_padding_and_gradients():
    torch.set_num_threads(2)
    x = encode('ACGT'*15)
    for mode in ['map', 'paired']:
        torch.manual_seed(11)
        model = EditRegressor(['c'], ['a'], mode).eval()
        assert model.parameter_count < 1_000_000
        _, pooled = model.features(x)
        torch.testing.assert_close(pooled, model.encoder(x), rtol=0, atol=0)
        mu, sigma = model.effects(x, torch.tensor([0]), torch.tensor([0, 0]), torch.tensor([0, 1]))
        assert mu[0] == sigma[0] == 0
        assert sigma[1] > 0
        loss = (mu[1]-1).square() + sigma[1]
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if mode == 'map':
            mask = torch.arange(70)[None] < 60
            padded = F_pad(x, 10)
            with torch.no_grad():
                a, b = model.edit_map(x, torch.tensor([0]))
                ap, bp = model.edit_map(padded, torch.tensor([0]), mask)
            torch.testing.assert_close(a, ap[:, :60], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(b, bp[:, :60], atol=1e-6, rtol=1e-5)
            assert ap[:, 60:].count_nonzero() == bp[:, 60:].count_nonzero() == 0


def F_pad(x, n):
    return torch.nn.functional.pad(x, (0, n))


def test_schedule_is_independent_of_model_rng_and_excludes_held_out():
    rows, replay, _ = toy()
    train = rows.loc[rows['split'] == 'train']
    scales = effect_scales(train, 1)
    means, stds = context_statistics(replay, 1)
    def schedule():
        ds = EditSchedule(train, ContextDataset(replay, means, stds), scales)
        return edit_loader(ds, steps=3)
    a, b = schedule(), schedule()
    torch.rand(1000)
    for x, y in zip(a, b, strict=True):
        assert x['variant_ids'] == y['variant_ids']
        assert x['replay_ids'] == y['replay_ids']
    with pytest.raises(ValueError):
        effect_scales(rows, 1)


def test_decisions_blind_oracle_calibration_and_query_budget():
    rows, _, _ = toy()
    validation = rows.loc[rows['split'] == 'validation'].reset_index(drop=True)
    test = rows.loc[rows['split'] == 'test'].reset_index(drop=True)
    mu = test['delta'].to_numpy()
    sigma = np.ones(len(mu))*.1
    calibration = calibrate_residual_scale(validation, mu, sigma)
    with pytest.raises(ValueError):
        calibrate_residual_scale(test, mu, sigma)
    with pytest.raises(ValueError):
        select_panel(test, mu, 2)
    report = evaluate_edits(test, mu, sigma, calibration, ks=(2,))
    assert report['pools'][0]['policies']['predicted_effect']['2']['regret'] == 0
    with pytest.raises(ValueError):
        evaluate_edits(test, mu, sigma*np.nan, calibration)
    for policy in ['greedy', 'random', 'adaptive_ucb']:
        pool = MeasuredPool(test['variant_id'].tolist(), mu)
        result = replay_selection(pool, -mu, sigma, budget=4, policy=policy)
        assert len(pool.observed) == result['unique_measured_queries'] == 4
        assert len({r['candidate_id'] for r in result['trace']}) == 4
        with pytest.raises(ValueError):
            pool.query(next(iter(pool.observed)))


def test_effect_training_exact_resume_and_inference(tmp_path):
    torch.set_num_threads(2)
    rows, replay, manifest = toy()
    initialization = tmp_path/'encoder.pt'
    torch.manual_seed(7)
    torch.save({'format': 'gated_basset_features_v1', 'metadata': {'training_partition': 'train'},
                'encoder_state': EditRegressor(['c'], ['a']).encoder.state_dict()}, initialization)
    args = dict(mode='map', initialization=initialization, provenance={'toy': 'fixed'}, epochs=2,
                patience=0, steps=1)
    train_edits(rows, replay, manifest, tmp_path/'continuous', **args)
    train_edits(rows, replay, manifest, tmp_path/'resumed', stop_after_epochs=1, **args)
    assert not (tmp_path/'resumed/test_predictions.npz').exists()
    train_edits(rows, replay, manifest, tmp_path/'resumed', resume=True, **args)
    a = torch.load(tmp_path/'continuous/checkpoint_last.pt', weights_only=False)
    b = torch.load(tmp_path/'resumed/checkpoint_last.pt', weights_only=False)
    for key in a['model_state']:
        torch.testing.assert_close(a['model_state'][key], b['model_state'][key], rtol=0, atol=0)
    spec = importlib.util.spec_from_file_location('predict', Path('scripts/predict_reg_edits.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = module.predict_edits_checkpoint(tmp_path/'continuous/checkpoint_best.pt', 'ACGT'*12, 'c')
    assert output['candidates_scored'] == 144
    assert output['label_kind'] == 'unmeasured_model_estimate'
