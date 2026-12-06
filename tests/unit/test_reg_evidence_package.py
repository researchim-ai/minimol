import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from safetensors.torch import save_file

from minimol.models.blocks import count_parameters
from minimol.models.tiny_screen import TinyScreen
from minimol.reg_evidence_package import build_package, sha, validate_result, verify_package
from minimol.reg_tiny_runtime import TinyRegManifest, architecture_hashes


def evidence():
    protocol = {'version': 'reg_independent_v1', 'source_stage': 'fixture', 'selected_recipe': 'positional',
        'seeds': [11, 23, 47], 'models': [], 'input_hashes': {}}
    for seed in protocol['seeds']:
        for recipe in ['huber', 'positional']:
            run = f'fixture/runs/seed{seed}/{recipe}'
            protocol['models'].append({'seed': seed, 'recipe': recipe, 'run': run,
                                      'temperature': 1.2, 'constant_scale': None})
            protocol['input_hashes'][run+'/checkpoint_best.pt'] = 'c'*64
    result = {'evaluation_decision': 'PASS_ON_THIS_HOLDOUT', 'evaluation_split': 'test',
        'selected_recipe': 'positional', 'test_labels_opened': True, 'probability_map_refit': False,
        'model_selection_on_test': False, 'candidate_brier': .095, 'baseline_brier': .1,
        'mean_brier_delta': -.005, 'relative_brier_gain': .05, 'paired_group_ci95': [-.006, -.004],
        'seed_deltas': [-.004, -.005, -.006], 'assay_choice_accuracy_delta': .005,
        'groups': 40, 'objects': 100}
    return protocol, result


def make_package(tmp_path, monkeypatch):
    protocol, result = evidence()
    followup, stage = tmp_path/'followup', tmp_path/'stage'
    (followup/'evaluation').mkdir(parents=True)
    stage.mkdir()
    for path, value in [(followup/'protocol.json', protocol), (followup/'evaluation/result.json', result),
                        (followup/'protocol.opened.json', {}), (followup/'evaluation/leakage_audit.json', {}),
                        (stage/'confirmation.json', {})]:
        path.write_text(json.dumps(value))
    import minimol.reg_evidence_package as module
    import minimol.reg_tiny_bundle as bundles

    monkeypatch.setattr(module, 'verified_evidence', lambda _: (protocol, result, stage))

    def exporter(stage, run, cache, out):
        out = Path(out)
        out.mkdir(parents=True)
        seed = next(m['seed'] for m in protocol['models'] if m['run'] == run and m['recipe'] == 'positional')
        model = TinyScreen('positional', n_assays=3)
        save_file(model.state_dict(), str(out/'model.safetensors'))
        metadata = TinyRegManifest(recipe='positional', assays=['K562', 'HepG2', 'SK-N-SH'], seed=seed,
            param_count=count_parameters(model), weights_sha256=sha(out/'model.safetensors'), data_sha256='b'*64,
            source_checkpoint_sha256='c'*64, architecture_hashes=architecture_hashes(), temperature=1.2,
            calibration_thresholds=[.25, .75, 1.25, 1.75], training_length_min=97, training_length_max=200,
            calibration_device_type='cuda')
        (out/'manifest.json').write_text(metadata.model_dump_json())
        (out/'MODEL_CARD.md').write_text('synthetic package test fixture')
    monkeypatch.setattr(bundles, 'export_tiny_reg', exporter)
    out = tmp_path/'package'
    build_package(followup, tmp_path/'cache', out)
    return out


def test_evidence_gates_reject_no_go_and_inconsistent_claims():
    protocol, result = evidence()
    validate_result(result, protocol)
    changed = copy.deepcopy(result)
    changed['evaluation_decision'] = 'NO_GO'
    with pytest.raises(ValueError, match='passing'):
        validate_result(changed, protocol)
    changed = copy.deepcopy(result)
    changed['relative_brier_gain'] = .9
    with pytest.raises(ValueError, match='scientific gates'):
        validate_result(changed, protocol)


def test_package_is_relocatable_and_infers_without_training_repo(tmp_path, monkeypatch):
    package = make_package(tmp_path, monkeypatch)
    moved = tmp_path/'relocated'
    package.rename(moved)
    info = verify_package(moved)
    assert info['default_seed'] == 11
    assert 'not the default model alone' in info['evidence_scope']
    assert not any(p.suffix in {'.npz', '.npy', '.parquet', '.pt', '.pth'} for p in moved.rglob('*'))
    request = tmp_path/'request.json'
    request.write_text(json.dumps({'candidates': [{'id': 'smoke', 'sequence': 'ACGT'*50}]}))
    output = tmp_path/'predictions.json'
    result = subprocess.run([sys.executable, str(moved/'predict.py'), '--input', str(request), '--out', str(output)],
        cwd=tmp_path, env={**os.environ, 'PYTHONPATH': '', 'OMP_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''},
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    prediction = json.loads(output.read_text())
    assert prediction['predictions'][0]['id'] == 'smoke'
    assert prediction['recorded_family_evidence']['family_holdout_result'] == 'PASS_ON_THIS_HOLDOUT'
    assert not prediction['calibration_device_type_matches']
    assert verify_package(moved)['status'] == 'PASS'


def test_checksum_extra_files_and_default_seed_tampering_are_rejected(tmp_path, monkeypatch):
    root = make_package(tmp_path, monkeypatch)
    manifest = root/'package.json'
    original = manifest.read_text()
    changed = json.loads(original)
    changed['default_seed'] = 47
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='claim differs'):
        verify_package(root)
    manifest.write_text(original)
    extra = root/'accidentally_copied_test.npz'
    extra.write_bytes(b'do not ship data')
    with pytest.raises(ValueError, match='inventory'):
        verify_package(root)
    extra.unlink()
    with (root/'models/seed11/model.safetensors').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        verify_package(root)
