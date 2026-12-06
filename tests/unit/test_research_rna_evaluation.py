import numpy as np
import pytest

from minimol import research_rna_evaluation as evaluation
from minimol.hub.core import digest, read_json, write_json
from minimol.tracking import sha256_file


def predictions(y, candidate=1.):
    return dict(candidate=np.stack([y+candidate, y-candidate, y+candidate]),
                old_cnn=np.stack([y+2]*3), mlp=np.stack([y+3]*3), ridge=np.stack([y+4]))


def test_primary_metric_is_seed_mean_loss_not_ensemble_prediction():
    y = np.arange(6, dtype=float)
    result = evaluation.score_arrays(y, predictions(y), np.arange(len(y)))
    assert result['metrics']['candidate']['mean_seed_mae'] == 1.
    assert result['comparisons']['old_cnn']['relative_mae_gain'] == .5
    assert result['comparisons']['old_cnn']['descriptive_CI95'] == [-1., -1.]
    assert result['primary_success'] is True
    assert abs(predictions(y)['candidate'].mean(axis=0)-y).mean() < 1.


def test_success_needs_prespecified_magnitude_and_all_seeds():
    y = np.arange(6, dtype=float)
    assert evaluation.score_arrays(y, predictions(y, candidate=1.999), np.arange(6))['primary_success'] is False
    p = predictions(y)
    p['candidate'] = p['candidate'][:2]
    with pytest.raises(ValueError, match='all fixed-seed'):
        evaluation.score_arrays(y, p, np.arange(6))
    with pytest.raises(ValueError, match='aligned finite'):
        evaluation.score_arrays(np.array([1., np.nan]), {}, np.arange(2))


def test_no_test_access_before_development_gate(tmp_path, monkeypatch):
    plan = read_json('configs/research/rna_final_evaluation_plan_v1.json')
    write_json(tmp_path/'plan.json', plan)
    write_json(tmp_path/'summary/report.json', dict(schema='minimol_rna_long_recipe_summary_v1', development_gate_passed=False))
    def forbidden(*args, **kwargs):
        pytest.fail('must not inspect source before gate')
    monkeypatch.setattr(evaluation, 'load_holdout', forbidden)
    with pytest.raises(ValueError, match='development gate'):
        evaluation.freeze(tmp_path/'plan.json', tmp_path/'summary', tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_frozen_plan_or_model_changes_are_detected(tmp_path):
    plan = {'test_role': 'fixture'}
    write_json(tmp_path/'plan.json', plan)
    write_json(tmp_path/'manifest.json', {})
    write_json(tmp_path/'model_report.json', {'parameters': 40065})
    lock = dict(schema='minimol_rna_final_evaluation_lock_v1', assembly=str(tmp_path),
                code_sha256=sha256_file(evaluation.__file__), recipe_sha256=sha256_file(evaluation.recipe.__file__),
                assembly_manifest_sha256=sha256_file(tmp_path/'manifest.json'),
                plan_sha256=sha256_file(tmp_path/'plan.json'),plan_identity=digest(plan),
                report_pins={str(tmp_path/'model_report.json'):sha256_file(tmp_path/'model_report.json')})
    lock['identity'] = digest(lock)
    write_json(tmp_path/'lock.json',lock)
    evaluation.validate_lock(tmp_path)
    write_json(tmp_path/'model_report.json', {'parameters': 1})
    with pytest.raises(ValueError, match='frozen model/plan'):
        evaluation.validate_lock(tmp_path)


def test_raw_payload_hash_is_checked_before_normalizing(tmp_path, monkeypatch):
    payload = tmp_path/'raw.csv.gz'
    payload.write_bytes(b'changed source')
    monkeypatch.setattr(evaluation, 'workspace_path', lambda *args:payload)
    monkeypatch.setattr(evaluation.pd, 'read_csv', lambda *a, **k:pytest.fail('must reject hash before reading source'))
    with pytest.raises(ValueError, match='payload changed'):
        evaluation.load_holdout({}, {'source_payload':str(payload)})


def test_saved_metrics_recompute_and_tamper_guard(tmp_path, monkeypatch):
    import pandas as pd

    y = np.arange(6, dtype=float)
    p = predictions(y)
    saved = pd.DataFrame(dict(target=y, group_id=np.arange(6)))
    for family, rows in p.items():
        for seed, row in zip([11, 29, 47], rows):
            saved[f'{family}_{seed}'] = row
    saved.to_parquet(tmp_path/'test_predictions.parquet',index=False)
    result = evaluation.score_arrays(y,p,np.arange(6))
    report = dict(schema='minimol_rna_final_evaluation_v1',code_sha256=sha256_file(evaluation.__file__),
                  lock_path='fixture',lock_identity='fixture',test_rows=6,**result,
                  files={'test_predictions.parquet':sha256_file(tmp_path/'test_predictions.parquet')})
    write_json(tmp_path/'report.json',report)
    monkeypatch.setattr(evaluation,'validate_lock',lambda root:({'identity':'fixture'},{}))
    assert evaluation.verify(tmp_path)['primary_success'] is True
    write_json(tmp_path/'report.json',report | dict(primary_success=False))
    with pytest.raises(ValueError,match='aggregate metrics differ'):
        evaluation.verify(tmp_path)


def test_evaluation_tools_are_typed_and_have_explicit_inputs():
    from minimol.research import capabilities
    tools = capabilities()['tools']
    assert tools['rna.evaluation.freeze']['required'] == ['config','bundle']
    assert tools['rna.recipe.summarize']['required'] == ['config']
