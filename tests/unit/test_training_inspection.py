import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('inspect_training', Path(__file__).parents[2]/'scripts/inspect_training.py')
inspector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspector)


def setup(tmp_path):
    proc = tmp_path/'proc'
    boot = proc/'sys/kernel/random/boot_id'
    boot.parent.mkdir(parents=True)
    boot.write_text('new-boot')
    for pid in [101, 102]:
        p = proc/str(pid)/'stat'
        p.parent.mkdir()
        p.write_text(f'{pid} (python with spaces) '+' '.join(['S']+['0']*18+['900']))
    stage = tmp_path/'stage'
    journal = stage/'execution/status.json'
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({'status': 'running', 'coordinator_pid': 101,
        'child': {'pid': 102, 'start_token': '900'}, 'attempts': [{'started_unix': 100}]}))
    record = stage/'coordinator_process.json'
    record.write_text(json.dumps({'pid': 101, 'start_token': '900', 'boot_id': 'new-boot'}))
    return proc, stage, record


def test_inspection_requires_pid_identity_and_detects_reboot(tmp_path):
    proc, stage, record = setup(tmp_path)
    assert inspector.stage_snapshot(stage, proc=proc)['status'] == 'running'
    record.write_text(json.dumps({'pid': 101, 'start_token': '900', 'boot_id': 'old-boot'}))
    result = inspector.stage_snapshot(stage, proc=proc)
    assert result['status'] == 'interrupted_or_stale'
    assert result['coordinator'] == 'previous_boot'


def test_inspection_detects_pid_reuse_dead_worker_and_stale_quality(tmp_path):
    proc, stage, _ = setup(tmp_path)
    quality = stage/'quality/latest.json'
    quality.parent.mkdir()
    quality.write_text(json.dumps({'development_decision': 'PASS_FOR_CONFIRMATION', 'observed_unix': 50}))
    assert inspector.stage_snapshot(stage, proc=proc)['quality']['stale']
    (proc/'102/stat').write_text('102 (reused) '+' '.join(['S']+['0']*18+['901']))
    assert inspector.stage_snapshot(stage, proc=proc)['worker'] == 'pid_reused'
    (proc/'102/stat').unlink()
    assert inspector.stage_snapshot(stage, proc=proc)['status'] == 'interrupted_or_stale'


def test_missing_process_record_does_not_claim_verified_training(tmp_path):
    proc, stage, record = setup(tmp_path)
    record.unlink()
    assert inspector.stage_snapshot(stage, proc=proc)['status'] == 'running_unverified'
