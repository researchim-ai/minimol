import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from test_panel_studio import assembly as assembly

from minimol.hub.panel_group_calibration import fit, group_mean, group_weights, run, select, verify
from minimol.hub.panel_model import train
from minimol.tracking import sha256_file


def test_scaffold_weights_equalize_mass_and_temperature_ignores_group_replication():
    z = np.array([-4., 4., -2., 2.])
    y = np.array([0., 1., 1., 0.])
    g = np.array(['a', 'a', 'b', 'b'])
    indices = np.r_[np.tile([0, 1], 40), [2, 3]]
    w = group_weights(g[indices])
    assert w[g[indices] == 'a'].sum() == pytest.approx(w[g[indices] == 'b'].sum())
    assert w.mean() == pytest.approx(1.)
    assert group_mean(y[indices], g[indices]) == pytest.approx(y.mean())
    a = fit(z, y, g, 'group_temperature')
    b = fit(z[indices], y[indices], g[indices], 'group_temperature')
    assert a['a'] == pytest.approx(b['a'], abs=1e-6)
    with pytest.raises(ValueError):
        group_weights([])


def test_dual_guard_crossfits_scaffolds_and_improves_both_risks():
    rng = np.random.default_rng(42)
    z = rng.normal(0, 5, 600)
    y = rng.binomial(1, expit(z/3.5)).astype(float)
    groups = np.repeat(np.arange(100), 6)
    p, heads, folds = select(z[:, None], y[:, None], groups)
    chosen = heads[0]['selected']
    assert chosen != 'identity' and p[0]['a'] > 0
    for key in ['oof_molecule_brier', 'oof_scaffold_brier']:
        assert heads[0][key][chosen] <= .99*heads[0][key]['identity']
    for ci in heads[0]['comparisons'].values():
        assert ci['descriptive_CI95'][1] < 0
    frame = pd.DataFrame(folds)
    frame['group'] = groups[frame.calibration_row]
    assert frame.groupby('group').fold.nunique().max() == 1
    assert select(z[:, None], y[:, None], groups) == (p, heads, folds)


def test_sparse_labels_and_bad_alignment_do_not_fit():
    z = np.zeros((100, 2))
    y = np.column_stack([np.full(100, np.nan), np.r_[np.ones(99), 0]])
    p, _, folds = select(z, y, np.arange(100))
    assert all(v['method'] == 'identity' for v in p) and folds == []
    with pytest.raises(ValueError, match='binary'):
        select(z, np.full_like(z, np.inf), np.arange(100))
    with pytest.raises(ValueError, match='aligned'):
        select(z, y, np.arange(100)[:, None])


def test_all_decisions_sealed_before_validation_and_base_weights_unchanged(assembly, monkeypatch):
    root, workspace = assembly
    bases = [workspace/f'artifacts/base{s}' for s in [11, 29, 47]]
    for seed, base in zip([11, 29, 47], bases, strict=True):
        train(root, base, seed=seed, epochs=1, seconds=20)
    hashes = [sha256_file(p/'model.pt') for p in bases]
    out = workspace/'artifacts/group_calibration'
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        if str(path).endswith('validation.parquet'):
            from minimol.hub.core import read_json
            assert len(read_json(out/'selection.json')['models']) == 4
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, 'read_parquet', guarded)
    report = run(root, bases, out)
    assert report['new_network_fits'] == 0 and not report['automatic_promotion']
    assert verify(out)['models'] == 4
    assert hashes == [sha256_file(p/'model.pt') for p in bases]
    from minimol.hub.panel_group_runtime import export, predict, probabilities
    exported = workspace/'artifacts/group_predictor'
    metadata = export(out, 'ensemble3', exported)
    assert metadata['parameters_total'] == 892836 and metadata['model_count'] == 3
    frame = pd.DataFrame([dict(smiles='CCO')])
    actual, _ = probabilities(exported, frame)
    from minimol.hub.panel_calibration_v2 import raw_logits
    logits, _ = raw_logits(bases, frame)
    assert np.allclose(actual, expit(logits), atol=1e-7)
    assert len(predict(exported, [dict(smiles='CCO')])[0]['probabilities']) == 12
    from minimol.hub.panel_benchmark import benchmark as reference_benchmark
    from minimol.hub.panel_benchmark import load_pools
    from minimol.hub.panel_group_runtime import benchmark, verify_benchmark
    reference = workspace/'artifacts/reference'
    reference_benchmark(root, bases[0], reference, budget=4)
    replay_path = workspace/'artifacts/group_replay'
    benchmark(exported, reference, replay_path)
    assert verify_benchmark(replay_path)['strategies'] == 6
    from minimol.hub.core import read_json
    before, private_before, _ = load_pools(reference/'validation_pools')
    after, private_after, _ = load_pools(replay_path/'validation_pools')
    assert private_before == private_after
    for a, b in zip(before, after, strict=True):
        assert {k: v for k, v in a.items() if k != 'probabilities'} == {k: v for k, v in b.items() if k != 'probabilities'}
    changed = read_json(replay_path/'episodes.json')
    changed['random'][0]['curve'][0]['accuracy'] = -1
    from minimol.hub.core import write_json
    write_json(replay_path/'episodes.json', changed)
    with pytest.raises(ValueError, match='files changed'):
        verify_benchmark(replay_path)
    for model in report['evaluations'].values():
        assert model['macro']['raw'] == model['macro']['selected']
    (out/'selection.json').write_text('{}')
    with pytest.raises(ValueError, match='file changed'):
        verify(out)
    with pytest.raises(ValueError, match='file changed'):
        predict(exported, [dict(smiles='CCO')])
