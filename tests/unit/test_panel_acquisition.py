import copy

import numpy as np
import pandas as pd
import pytest
import torch
from test_panel_studio import assembly as assembly

from minimol.hub.panel_acquisition import (
    Actor,
    choose,
    episode,
    features,
    make_tasks,
    read_tasks,
    train,
    verify,
    write_tasks,
)
from minimol.hub.panel_data import TRIAGE_ASSAYS
from minimol.hub.panel_env import PanelEnv
from minimol.tracking import sha256_file


def test_actor_features_and_actions_cannot_see_unqueried_outcomes():
    torch.manual_seed(11)
    actor = Actor()
    p = [[.2, .5, .3], [.6, .1, .2]]
    a = PanelEnv(['a', 'b'], TRIAGE_ASSAYS, p, [[0, 0, 0], [1, 0, 0]], budget=3)
    b = PanelEnv(['a', 'b'], TRIAGE_ASSAYS, p, [[0, 1, 1], [0, 1, 1]], budget=3)
    oa, ob = a.reset(), b.reset()
    aa, xa = features(oa)
    ab, xb = features(ob)
    assert aa == ab and torch.equal(xa, xb) and xa.shape == (6, 12)
    assert choose(oa, actor) == choose(ob, actor)
    query = dict(candidate_id='a', assay=TRIAGE_ASSAYS[0])
    oa, ob = a.step(query), b.step(query)
    assert torch.equal(features(oa)[1], features(ob)[1])
    assert query not in features(oa)[0]
    assert choose(oa, actor) in features(oa)[0]


def test_reward_telescopes_to_declared_profile_objective_and_updates_actor():
    torch.manual_seed(11)
    actor = Actor()
    task = dict(candidate_ids=['a', 'b'], assays=TRIAGE_ASSAYS, probabilities=[[.2, .5, .3], [.6, .1, .2]], budget=4)
    result, logps, rewards, entropies = episode(task, [[0, 0, 0], [1, 0, 0]], actor, training=True)
    first, last = result['curve'][0], result['curve'][-1]
    expected = first['brier']-last['brier']+.25*(last['accuracy']-first['accuracy'])+.02*(last['certified_coverage']-first['certified_coverage'])
    assert sum(rewards) == pytest.approx(expected)
    before = copy.deepcopy(actor.state_dict())
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    loss = -(torch.stack(logps)*torch.tensor(np.cumsum(rewards[::-1])[::-1].copy())).mean()-.01*torch.stack(entropies).mean()
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(before[k], v) for k, v in actor.state_dict().items())


def test_training_rejects_calibration_before_private_access(tmp_path, monkeypatch):
    from minimol.hub import panel_acquisition as module
    rows = pd.DataFrame([dict(entity_id=f'e{i}', group_id=f'g{i}', smiles='CCO', **dict.fromkeys(TRIAGE_ASSAYS, 0.)) for i in range(8)])
    public, private = make_tasks(rows, np.full((8, 3), .2), 'calibration')
    path = tmp_path/'pools'
    write_tasks(path, public, private, 'calibration')
    original = module.read_json
    def guarded(path):
        assert path.name != 'private.json'
        return original(path)
    monkeypatch.setattr(module, 'read_json', guarded)
    with pytest.raises(ValueError, match='before private'):
        read_tasks(path, training=True)
    rows.loc[0, TRIAGE_ASSAYS[0]] = np.nan
    with pytest.raises(ValueError, match='complete'):
        make_tasks(rows, np.full((8, 3), .2), 'train')
    with pytest.raises(ValueError, match='train/calibration'):
        make_tasks(rows, np.full((8, 3), .2), 'validation')


def test_train_seals_actor_before_validation_and_replays_saved_weights(assembly, monkeypatch):
    from minimol.hub import panel_benchmark
    from minimol.hub.core import digest, read_json, write_json
    from minimol.hub.panel_calibration_v2 import fit_wrapper
    from minimol.hub.panel_group_runtime import benchmark
    from minimol.hub.panel_model import train as train_model
    from minimol.hub.panel_raw_ensemble import export
    root, workspace = assembly
    calibration = pd.read_parquet(root/'calibration.parquet')
    extra = calibration.copy()
    extra['entity_id'] += '-extra'
    extra['group_id'] += '-extra'
    pd.concat([calibration, extra], ignore_index=True).to_parquet(root/'calibration.parquet', index=False)
    manifest = read_json(root/'manifest.json')
    manifest.pop('identity')
    manifest['files']['calibration.parquet'] = sha256_file(root/'calibration.parquet')
    manifest['identity'] = digest(manifest)
    write_json(root/'manifest.json', manifest)
    bases = [workspace/f'artifacts/base{s}' for s in [11, 29, 47]]
    for seed, base in zip([11, 29, 47], bases, strict=True):
        train_model(root, base, seed=seed, epochs=1, seconds=20)
    wrapper, raw = workspace/'artifacts/wrapper', workspace/'artifacts/raw'
    fit_wrapper(root, bases, wrapper)
    export(wrapper, raw)
    original = workspace/'artifacts/original'
    panel_benchmark.benchmark(root, bases[0], original, budget=12)
    reference = workspace/'artifacts/reference'
    benchmark(raw, original, reference)
    out = workspace/'artifacts/actor'
    original_read = panel_benchmark.read_json
    def guarded(path):
        if str(path).endswith('private.json') and 'validation_pools' in str(path):
            assert (out/'selection.json').is_file(), 'validation before actor seal'
        return original_read(path)
    monkeypatch.setattr(panel_benchmark, 'read_json', guarded)
    hashes = [sha256_file(p/'model.pt') for p in bases]
    result = train(root, raw, reference, out, episodes=2, seconds=20)
    assert result['actor_parameters'] == 449 and result['parameters_total'] == 893285
    assert result['automatic_promotion'] is False
    assert hashes == [sha256_file(p/'model.pt') for p in bases]
    assert verify(out)['strategies'] == 7
    seal = read_json(out/'selection.json')
    assert seal['training_episodes'] == 2 and seal['selected_episode'] == 2
    assert not seal['validation_used_for_actor_fit_or_selection']
    with pytest.raises(ValueError, match='before private'):
        read_tasks(out/'calibration_pools', training=True)
    (out/'actor.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='files changed'):
        verify(out)
