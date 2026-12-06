import importlib.util
import json


def module():
    spec = importlib.util.spec_from_file_location('reg_resources_test', 'scripts/wait_reg_resources.py')
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_wait_requires_both_memory_and_prior_stage_completion(tmp_path):
    cli = module()
    plan, after = tmp_path/'plan.json', tmp_path/'after.json'
    plan.write_text('{}')
    after.write_text(json.dumps({'status': 'running'}))
    config = {'plan': str(plan), 'plan_sha256': cli.digest(plan), 'after_status': str(after),
              'deadline_unix': 100., 'minimum_available_gib': 10}
    assert cli.condition(config, now=1, available_kib=20*1024**2) == 'waiting_for_after_stage'
    after.write_text(json.dumps({'status': 'completed'}))
    assert cli.condition(config, now=1, available_kib=1024**2) == 'waiting_for_memory'
    assert cli.condition(config, now=1, available_kib=12*1024**2) == 'ready'
    assert cli.condition(config, now=101, available_kib=12*1024**2) == 'deadline_reached'
    plan.write_text('changed')
    assert cli.condition(config, now=1, available_kib=12*1024**2) == 'inputs_changed'


def test_changed_stage_never_launches_duplicate(tmp_path, monkeypatch):
    cli = module()
    plan, after, stage = [tmp_path/name for name in ['plan.json', 'after.json', 'stage.json']]
    plan.write_text('{}')
    after.write_text(json.dumps({'status': 'completed'}))
    stage.write_text('new status')
    config = {'plan': str(plan), 'plan_sha256': cli.digest(plan), 'after_status': str(after),
              'deadline_unix': 100., 'minimum_available_gib': 10,
              'stage_status': str(stage), 'stage_status_sha256': '0'*64,
              'created_unix': 0., 'maximum_resume_launches': 1, 'source_sha256': cli.digest(cli.__file__)}
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(cli, 'condition', lambda value: 'ready')
    launched = []
    monkeypatch.setattr(cli.subprocess, 'Popen', lambda *a, **k: launched.append(a))
    cli.wait(path)
    assert not launched
    assert json.loads((tmp_path/'resource_status.json').read_text())['status'] == 'stage_changed_no_duplicate_launch'
