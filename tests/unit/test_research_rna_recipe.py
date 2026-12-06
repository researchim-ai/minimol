import numpy as np
import pandas as pd
import pytest
from test_research_rna_encoder import reference as reference
from test_research_specs import assembly_factory as assembly_factory

from minimol import research_rna_encoder as encoder
from minimol import research_rna_series as baseline
from minimol.hub.core import read_json, write_json
from minimol.research_rna_recipe import (
    fit,
    learning_rate,
    predict,
    preflight,
    summarize,
    train,
    verify,
)
from minimol.tracking import sha256_file


@pytest.fixture
def recipe_case(reference):
    root, workspace, _, config = reference
    cfg = read_json(config)
    cfg['epochs'] = 10
    write_json(config, cfg)
    base = workspace/'artifacts/encoder'
    encoder.train(config, base)
    seed_protocol = workspace/'artifacts/seeds.json'
    write_json(seed_protocol, dict(schema_version='minimol_rna_encoder_stability_protocol_v1',
               base=str(base), base_report_sha256=sha256_file(base/'report.json'), seeds=[11, 29, 47]))
    series = workspace/'artifacts/series'
    baseline.suite(seed_protocol, series)
    protocol = workspace/'artifacts/recipe.json'
    write_json(protocol, dict(schema_version='minimol_rna_long_recipe_protocol_v1',
               baseline_series=str(series), baseline_report_sha256=sha256_file(series/'report.json')))
    return root, workspace, base, protocol


def test_schedule_preserves_prefix_and_anneals_to_floor():
    assert all(learning_rate(e) == .001 for e in range(1, 11))
    assert .00005 < learning_rate(11) < .001
    assert learning_rate(30) == .00005
    assert all(learning_rate(e) > learning_rate(e+1) for e in range(10, 30))
    with pytest.raises(ValueError):
        learning_rate(31)


def test_unchanged_prefix_matches_old_updates_exactly(reference):
    _, workspace, _, config = reference
    base = workspace/'artifacts/encoder'
    encoder.train(config, base)
    cfg, stats, old, _, _, v, x, vx, target, _ = baseline.prepare(base)
    model, trace = fit(x, target, vx, v.value.to_numpy(float), stats, 11, epochs=3, fixed_epochs=2, seconds=20)
    prefix = [{k: r[k] for k in ['epoch', 'train_loss', 'validation']} for r in trace['history'][:2]]
    assert prefix == old['history']
    assert sum(p.numel() for p in model.parameters()) == 40065
    assert trace['completed_epochs'] == 3


def test_three_seed_fit_reload_summary_context_and_no_test_access(recipe_case, monkeypatch):
    root, workspace, base, protocol = recipe_case
    before = sha256_file(base/'model.pt')
    original = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert path.name in {'train.parquet', 'validation.parquet', 'validation_predictions.parquet'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    paths = [workspace/f'artifacts/new{s}' for s in [11, 29, 47]]
    for seed, path in zip([11, 29, 47], paths, strict=True):
        report = train(protocol, seed, path)
        assert report['first_ten_epochs_identical'] and report['completed_epochs'] == 30
        assert not report['architecture_changed'] and not report['test_labels_read']
        assert verify(path)['rows'] == 4
    summary = summarize(protocol, paths, workspace/'artifacts/summary')
    assert summary['parameters_per_model'] == 40065 and summary['default_seed'] == 11
    assert summary['best_seed_selected'] is False
    assert before == sha256_file(base/'model.pt')
    records = pd.read_parquet(root/'validation.parquet')[['sequence', 'assay_id', 'chemistry', 'cell', 'cds_context']].to_dict('records')
    result = predict(paths[0], records)
    saved = pd.read_parquet(paths[0]/'validation_predictions.parquet')
    assert np.allclose([r['prediction'] for r in result], saved.prediction, atol=1e-6)
    with pytest.raises(ValueError, match='context'):
        predict(paths[0], [dict(records[0], cell='other')])
    (paths[0]/'model.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact changed'):
        verify(paths[0])


def test_preregistered_protocol_rejects_changes(recipe_case):
    _, workspace, _, path = recipe_case
    protocol = read_json(path)
    write_json(path, protocol | dict(training_test_access=True))
    with pytest.raises(ValueError):
        preflight(path)
    write_json(path, protocol | dict(baseline_report_sha256='0'*64))
    with pytest.raises(ValueError, match='confirmation changed'):
        train(path, 11, workspace/'artifacts/never')
    assert not (workspace/'artifacts/never').exists()
