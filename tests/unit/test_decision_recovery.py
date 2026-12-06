import importlib.util
import json
from pathlib import Path

import pytest

from minimol.decision_lora import fingerprint


def module(name):
    path = Path(__file__).parents[2]/'scripts'/f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture(tmp_path):
    run = tmp_path/'run'
    run.mkdir()
    (run/'status.json').write_text('{"status":"running"}')
    checkpoint = run/'checkpoint-1000'
    checkpoint.mkdir()
    weights = checkpoint/'adapter_model.safetensors'
    weights.write_bytes(b'original')
    command = ['python', 'train.py', '--out', str(run), '--max-gpu-hours', '2', '--resume', str(checkpoint)]
    manifest = {'command': command, 'prior_elapsed_seconds': 3586,
                'resume_input_hashes': {str(weights): fingerprint(weights)}}
    return run, weights, command, manifest


def test_resume_retains_training_charge_and_checks_checkpoint(tmp_path):
    run, weights, command, manifest = fixture(tmp_path)
    validate = module('resume_decision_training').validate_recovery
    assert validate(manifest, command) == (run, 3586)
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError, match='input changed'):
        validate(manifest, command)


def test_recovery_rejects_budget_reset_command_drift_and_completed_training(tmp_path):
    run, _, command, manifest = fixture(tmp_path)
    validate = module('resume_decision_training').validate_recovery
    with pytest.raises(ValueError, match='command changed'):
        validate(manifest, command+['--lr', '.1'])
    for elapsed in [0, 7200, float('nan')]:
        with pytest.raises(ValueError, match='charge'):
            validate({**manifest, 'prior_elapsed_seconds': elapsed}, command)
    (run/'status.json').write_text(json.dumps({'status': 'completed'}))
    with pytest.raises(ValueError, match='completed'):
        validate(manifest, command)


def test_recovered_report_rejects_missing_metadata_receipt(tmp_path, monkeypatch):
    reporter = module('report_recovered_composition')
    monkeypatch.setattr(reporter, 'composition_snapshot', lambda _: {
        'development_decision': 'PASS_FOR_CONFIRMATION', 'gates': {}})
    result = reporter.snapshot(tmp_path)
    assert result['development_decision'] == 'NO_GO'
    assert result['gates']['recovery_provenance']['status'] == 'FAIL'
