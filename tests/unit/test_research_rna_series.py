import numpy as np
import pandas as pd
import pytest
from test_research_rna_encoder import reference as reference
from test_research_specs import assembly_factory as assembly_factory

from minimol import research_rna_encoder as frozen
from minimol.hub.core import write_json
from minimol.research_rna_series import aggregate, fit_seed, predict, prepare, suite, verify_suite
from minimol.tracking import sha256_file


def protocol(base):
    return dict(schema_version='minimol_rna_encoder_stability_protocol_v1', base=str(base),
                base_report_sha256=sha256_file(base/'report.json'), seeds=[11, 29, 47])


def test_seed11_exactly_reproduces_original_recipe(reference):
    _, workspace, _, config = reference
    base = workspace/'artifacts/encoder'
    frozen.train(config, base)
    cfg, stats, report, _, _, v, x, vx, target, saved = prepare(base)
    model, trace = fit_seed(x, target, vx, v.value.to_numpy(float), stats, cfg, 11)
    values = frozen.values(model, vx, stats['mean'], stats['scale'])
    assert np.array_equal(values, saved.prediction)
    assert trace['history'] == report['history']
    assert trace['best_epoch'] == report['best_epoch']


def test_full_suite_reload_aggregation_context_and_tamper(reference, monkeypatch):
    root, workspace, _, config = reference
    base = workspace/'artifacts/encoder'
    frozen.train(config, base)
    before = sha256_file(base/'model.pt')
    path = workspace/'artifacts/protocol.json'
    write_json(path, protocol(base))
    original = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert path.name in {'train.parquet', 'validation.parquet', 'validation_predictions.parquet'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    out = workspace/'artifacts/confirmation'
    result = suite(path, out)
    assert verify_suite(out)['seeds'] == 3
    assert result['new_network_fits'] == 2 and result['seed11_refit'] is False
    assert not result['best_seed_selected'] and not result['default_models_changed']
    assert before == sha256_file(base/'model.pt')
    stats = result['statistics']['mae']
    assert stats['sample_std'] == pytest.approx(np.std(stats['values'], ddof=1))
    records = pd.read_parquet(root/'validation.parquet')[['sequence', 'assay_id', 'chemistry', 'cell', 'cds_context']].to_dict('records')
    values = predict(out/'seed29', records)
    saved = pd.read_parquet(out/'seed29/validation_predictions.parquet')
    assert np.allclose([r['prediction'] for r in values], saved.prediction, atol=1e-6)
    with pytest.raises(ValueError, match='matched RNA'):
        predict(out/'seed29', [dict(records[0], chemistry='other')])
    (out/'seed47/model.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='files changed'):
        verify_suite(out)


@pytest.mark.parametrize('change', [dict(seeds=[11, 47, 29]), dict(test_access=True), dict(gpu=True), dict(new_network_fits=3), dict(unexpected=True)])
def test_invalid_protocol_rejected_before_output(reference, change):
    _, workspace, _, config = reference
    base = workspace/'artifacts/encoder'
    frozen.train(config, base)
    path = workspace/'artifacts/protocol.json'
    write_json(path, protocol(base) | change)
    out = workspace/'artifacts/confirmation'
    with pytest.raises(ValueError):
        suite(path, out)
    assert not out.exists()


def test_base_hash_guard_and_ordered_seed_aggregate(reference):
    _, workspace, _, config = reference
    base = workspace/'artifacts/encoder'
    frozen.train(config, base)
    path = workspace/'artifacts/protocol.json'
    write_json(path, protocol(base))
    (base/'report.json').write_text('{}')
    with pytest.raises(ValueError, match='original RNA report changed'):
        suite(path, workspace/'artifacts/confirmation')
    with pytest.raises(ValueError, match='ordered seeds'):
        aggregate([dict(seed=11), dict(seed=47), dict(seed=29)])


def test_agent_tools_expose_confirmation_and_verification():
    from minimol.research import capabilities
    tools = capabilities()['tools']
    assert tools['rna.series.run']['required'] == ['protocol']
    assert tools['rna.series.verify']['required'] == ['suite']
