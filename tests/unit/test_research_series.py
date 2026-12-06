import numpy as np
import pandas as pd
import pytest
import torch
from test_research_regression import regression_case as regression_case
from test_research_specs import assembly_factory as assembly_factory

from minimol.hub.core import read_json, write_json
from minimol.research_regression import train
from minimol.research_series import fit_seed, predict, prepare, suite, summarize, verify_suite
from minimol.tracking import sha256_file


def test_seed11_update_recipe_matches_frozen_original(regression_case):
    _, workspace, config_path = regression_case
    base = workspace/'artifacts/base'
    train(config_path, base)
    config, _, _, stats, t, v, x, vx, saved = prepare(base)
    mean, scale = stats['target']['mean'], stats['target']['scale']
    target = torch.tensor((t.value.to_numpy(float)-mean)/scale, dtype=torch.float32)
    model, trace = fit_seed(x, target, vx, v.value.to_numpy(float), mean, scale, config, 11)
    from minimol.research_regression import values
    assert np.allclose(values(model, vx, mean, scale), saved.prediction, atol=1e-7, rtol=0)
    assert trace['best_epoch'] == read_json(base/'report.json')['best_epoch']


def test_suite_reuses_seed11_preserves_default_and_verifies_all_reports(regression_case):
    root, workspace, config = regression_case
    base = workspace/'artifacts/base'
    train(config, base)
    before = sha256_file(base/'model.pt')
    protocol = read_json('configs/research/regression_stability_protocol_v1.json')
    protocol.update(tasks={'fixture': str(base)}, new_network_fits=2)
    path = workspace/'artifacts/protocol.json'
    write_json(path, protocol)
    out = workspace/'artifacts/series'
    report = suite(path, out)
    assert report['new_network_fits'] == 2 and report['seed11_refit'] is False
    assert report['default_models_changed'] is False and before == sha256_file(base/'model.pt')
    assert verify_suite(out)['seeds'] == 3
    stats = report['tasks']['fixture']['statistics']['mae']
    assert stats['sample_std'] == pytest.approx(np.std(stats['values'], ddof=1))
    records = pd.read_parquet(root/'validation.parquet')[['smiles', 'assay_id']].to_dict('records')
    assert len(predict(out/'fixture/seed29', records)) == 4
    (out/'fixture/seed47/model.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='files changed'):
        verify_suite(out)


def test_undefined_metrics_are_not_silently_averaged():
    reports = [dict(metrics=dict(mae=1., rmse=2., spearman=x)) for x in [.2, None, .4]]
    summary = summarize(reports)
    assert summary['spearman']['mean'] is None and summary['spearman']['defined_seeds'] == 2
    assert summary['mae']['sample_std'] == 0


def test_confirmation_rejects_test_access_before_creating_output(tmp_path, monkeypatch):
    from minimol.hub import core
    monkeypatch.setattr(core, 'WORKSPACE', tmp_path)
    protocol = read_json('configs/research/regression_stability_protocol_v1.json')
    protocol['test_access'] = True
    path = tmp_path/'protocol.json'
    write_json(path, protocol)
    out = tmp_path/'artifacts/series'
    with pytest.raises(ValueError, match='no-test'):
        suite(path, out)
    assert not out.exists()


def test_model_inventory_detects_changed_stability_evidence(tmp_path, capsys):
    import json

    from minimol.hub.__main__ import main
    card, evidence = tmp_path/'card.json', tmp_path/'evidence.json'
    write_json(card, {'status': 'LOCAL_RESEARCH_CANDIDATE'})
    write_json(evidence, {'seeds': [11, 29, 47]})
    registry = tmp_path/'registry.json'
    write_json(registry, dict(schema='minimol_model_series_v1', models=[dict(id='fixture', manifest=str(card),
               manifest_sha256=sha256_file(card), stability=dict(path=str(evidence), sha256=sha256_file(evidence)))]))
    main(['models', '--registry', str(registry)])
    assert json.loads(capsys.readouterr().out)[0]['local_stability_verified'] is True
    evidence.write_text('{}')
    main(['models', '--registry', str(registry)])
    result = json.loads(capsys.readouterr().out)[0]
    assert result['local_stability_verified'] is False and result['local_manifest_verified'] is True
