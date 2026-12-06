import hashlib
import json
import sys

import numpy as np
import pytest
import torch

from minimol.decision_lora import canonical
from minimol.models.blocks import count_parameters
from minimol.models.tiny_screen import TinyScreen, event_probability
from minimol.reg_tiny_bundle import export_tiny_reg
from minimol.reg_tiny_runtime import TinyRegPredictor, architecture_hashes, digest, encode_batch


def completed_run(tmp_path, recipe):
    stage, run, cache = tmp_path/'stage', tmp_path/'run', tmp_path/'cache'
    stage.mkdir()
    run.mkdir()
    (cache/'train').mkdir(parents=True)
    np.save(cache/'train/lengths.npy', np.array([8, 32], dtype=np.int32))
    assays = ['K562', 'HepG2', 'SK-N-SH']
    (cache/'manifest.json').write_text(json.dumps({'data_sha256': 'b'*64, 'assays': assays,
        'array_hashes': {'train/lengths.npy': digest(cache/'train/lengths.npy')}}))
    hashes = architecture_hashes()
    sources = {'models/tiny_screen.py': hashes['tiny_screen.py'], 'models/blocks.py': hashes['blocks.py'],
               'data/sequences.py': hashes['sequences.py'], 'array_manifest': digest(cache/'manifest.json')}
    torch.manual_seed(11)
    model = TinyScreen(recipe, n_assays=3).eval()
    with torch.no_grad():
        model.head.out.weight.fill_(.02)
        model.head.out.bias.fill_(.2)
    metadata = {'task': 'tiny_screen', 'recipe': recipe, 'seed': 11, 'data_sha256': 'b'*64,
                'source_hashes': sources, 'param_count': count_parameters(model), 'padding_policy': 'mask_aware',
                'assay_names': assays, 'scaler': {'mean': [10., 20., 30.], 'std': [3., 4., 5.]}}
    torch.save({'model_state': model.state_dict(), 'metadata': metadata,
                'training_state': {'plan': {'device_type': 'cpu'}}}, run/'checkpoint_best.pt')
    x, mask = encode_batch(['ACGT'*3, 'ACGTN'*3, 'TGCATGCA', 'G'*16])
    with torch.no_grad():
        output = model(x, mask)
        mu, scale = output if isinstance(output, tuple) else (output, torch.full_like(output, .7))
    y = torch.zeros_like(mu)
    selected = torch.ones_like(mu, dtype=torch.bool)
    thresholds = np.array([.25, .75, 1.25, 1.75], dtype=np.float32)
    p = event_probability(mu, torch.from_numpy(thresholds), scale, 1.3)
    report = {**metadata, 'temperature': 1.3, 'held_out_thresholds': thresholds.tolist(),
        'development_object_macro_brier': float(p.square().mean()), 'official_test_used': False,
        'official_validation_used': False, 'checkpoint_sha256': digest(run/'checkpoint_best.pt'),
        'per_assay': {name: {} for name in assays}}
    (run/'metrics.json').write_text(json.dumps(report))
    np.savez(run/'development_predictions.npz', mu=mu.numpy(), scale=scale.numpy(), y=y.numpy(), mask=selected.numpy(),
        sequence_hash=np.arange(4).astype(str), locus_group=np.array(['a', 'a', 'b', 'b']),
        held_out_thresholds=thresholds, temperature=np.array([1.3], dtype=np.float32))
    source = stage/'source.txt'
    source.write_text('frozen')
    argv = [sys.executable, '-c', 'pass', '--out', str(run)]
    outputs = [str(run/'metrics.json'), str(run/'development_predictions.npz')]
    plan = {'version': 2, 'gpu': '', 'journal_dir': str(stage/'execution'), 'max_wall_seconds': 10,
        'input_hashes': {str(source): digest(source)}, 'jobs': [{'name': f'seed11_{recipe}', 'argv': argv,
         'timeout_seconds': 10, 'expected_outputs': outputs}]}
    (stage/'execution_plan.json').write_text(json.dumps(plan))
    (stage/'execution').mkdir()
    (stage/'execution/status.json').write_text(json.dumps({'status': 'running',
        'plan_sha256': digest(stage/'execution_plan.json'), 'completed': {f'seed11_{recipe}': {
            'output_hashes': {p: digest(p) for p in outputs},
            'argv_sha256': hashlib.sha256(canonical(argv).encode()).hexdigest()}}}))
    return stage, run, cache, model


@pytest.mark.parametrize('recipe', ['huber', 'distribution', 'positional'])
def test_bundle_roundtrip_raw_output_probability_and_monotonicity(tmp_path, recipe):
    stage, run, cache, original = completed_run(tmp_path, recipe)
    out = tmp_path/'bundle'
    info = export_tiny_reg(stage, run, cache, out)
    predictor = TinyRegPredictor.load(out)
    candidates = [{'id': 'one', 'sequence': ' acguacgun '}, {'id': 'two', 'sequence': 'G'*16}]
    thresholds = [-1., .25, .75, 2.]
    result = predictor.predict(candidates, thresholds=thresholds)
    x, mask = encode_batch(['ACGTACGTN', 'G'*16])
    with torch.no_grad():
        values = original(x, mask)
        mu, scale = values if isinstance(values, tuple) else (values, torch.full_like(values, .7))
        probabilities = event_probability(mu, mu.new_tensor(thresholds), scale, 1.3)
    for i, row in enumerate(result['predictions']):
        for j, name in enumerate(predictor.manifest.assays):
            assert row['assays'][name]['location_log2fc'] == float(mu[i, j])
            np.testing.assert_allclose(row['assays'][name]['probability_above'], probabilities[i, j], atol=1e-7)
            assert np.all(np.diff(row['assays'][name]['probability_above']) <= 0)
    assert info['model_id'] == result['model_id']
    assert result['evidence_status'] == 'research_development_only'
    assert result['release_decision'] == 'NOT_READY'
    assert result['calibration_device_type_matches']
    assert result['thresholds_outside_calibration_range']
    with pytest.raises(ValueError, match='overwrite'):
        export_tiny_reg(stage, run, cache, out)


def test_weights_and_domain_validation_prevent_silent_bad_inference(tmp_path):
    stage, run, cache, _ = completed_run(tmp_path, 'distribution')
    out = tmp_path/'bundle'
    export_tiny_reg(stage, run, cache, out)
    model = TinyRegPredictor.load(out)
    with pytest.raises(ValueError, match='outside training'):
        model.predict([{'id': 'a', 'sequence': 'AC'}])
    with pytest.raises(ValueError, match='explicit boolean'):
        model.predict([{'id': 'a', 'sequence': 'AC'}], allow_out_of_domain='false')
    result = model.predict([{'id': 'a', 'sequence': 'AC'}], allow_out_of_domain=True)
    assert not result['predictions'][0]['within_training_length_range']
    with pytest.raises(ValueError, match='unique'):
        model.predict([{'id': 'a', 'sequence': 'ACGT'*3}]*2)
    with pytest.raises(ValueError, match='numeric'):
        model.predict([{'id': 'a', 'sequence': 'ACGT'*3}], thresholds=[float('nan')])
    with pytest.raises(ValueError, match='invalid DNA'):
        model.predict([{'id': 'a', 'sequence': 'ACGTXXAA'}])
    with (out/'model.safetensors').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='weights changed'):
        TinyRegPredictor.load(out)


def test_export_requires_verified_completed_producer_and_same_cache(tmp_path):
    stage, run, cache, _ = completed_run(tmp_path, 'huber')
    status = json.loads((stage/'execution/status.json').read_text())
    original = status['completed']
    status['completed'] = {}
    (stage/'execution/status.json').write_text(json.dumps(status))
    with pytest.raises(ValueError, match='producer receipt'):
        export_tiny_reg(stage, run, cache, tmp_path/'bundle')
    status['completed'] = original
    (stage/'execution/status.json').write_text(json.dumps(status))
    np.save(cache/'train/lengths.npy', np.array([8, 33], dtype=np.int32))
    with pytest.raises(ValueError, match='length array changed'):
        export_tiny_reg(stage, run, cache, tmp_path/'bundle')


def test_ranking_is_explicit_deterministic_and_does_not_claim_hit_enrichment(tmp_path):
    stage, run, cache, _ = completed_run(tmp_path, 'distribution')
    out = tmp_path/'bundle'
    export_tiny_reg(stage, run, cache, out)
    model = TinyRegPredictor.load(out)
    candidates = [{'id': name, 'sequence': 'ACGT'*3} for name in ['z', 'a', 'm']]
    ranked = model.rank(candidates, assay='K562', threshold=.75, top_k=2)
    assert [r['id'] for r in ranked['ranking']] == ['a', 'm']
    assert [r['rank'] for r in ranked['ranking']] == [1, 2]
    assert not ranked['experimental_hit_enrichment_validated']
    assert ranked['release_decision'] == 'NOT_READY'
    with pytest.raises(ValueError, match='unsupported assay'):
        model.rank(candidates, assay='unknown', threshold=.75)
