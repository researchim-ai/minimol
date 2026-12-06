import subprocess

import pytest

from minimol import research


def test_typed_tools_reject_shell_flags_and_unknown_parameters(tmp_path, monkeypatch):
    from minimol.hub import core
    monkeypatch.setattr(core, 'WORKSPACE', tmp_path)
    with pytest.raises(ValueError, match='schema/operation'):
        research.prepare(dict(operation='shell', parameters={'cmd': 'echo hi'}), tmp_path/'artifacts/run')
    with pytest.raises(ValueError, match='unknown'):
        research.prepare(dict(operation='data.list', parameters={'out': '/tmp/other'}), tmp_path/'artifacts/run')
    with pytest.raises(ValueError, match='CLI flag'):
        research.prepare(dict(operation='data.show', parameters={'source': '--help'}), tmp_path/'artifacts/run')
    with pytest.raises(ValueError):
        research.prepare(dict(operation='data.list', wall_seconds=0), tmp_path/'artifacts/run')
    assert research.capabilities()['actor_or_reinforce_required'] is False
    assert 'not implemented' in research.capabilities()['workflows']['vlm']


def test_runner_saves_real_command_and_hashes_logs(tmp_path, monkeypatch):
    from minimol.hub import core
    monkeypatch.setattr(core, 'WORKSPACE', tmp_path)
    out = tmp_path/'artifacts/catalog'
    report = research.execute(dict(operation='data.list', parameters={'domain': 'molecule'}, wall_seconds=30), out)
    assert report['status'] == 'SUCCEEDED'
    assert report['command'][1:4] == ['-m', 'minimol.hub', 'list']
    assert 'tox21' in (out/'stdout.log').read_text()
    assert (out/'request.json').exists() and (out/'report.json').exists()
    with pytest.raises(ValueError, match='preserve'):
        research.execute(dict(operation='data.list'), out)


def test_timeout_kills_only_invocation_group_and_records_failure(tmp_path, monkeypatch):
    from minimol.hub import core
    monkeypatch.setattr(core, 'WORKSPACE', tmp_path)
    calls = []
    class Process:
        pid = 123456
        attempts = 0
        def wait(self, timeout=None):
            self.attempts += 1
            if self.attempts == 1:
                raise subprocess.TimeoutExpired('tool', timeout)
            return -9
    monkeypatch.setattr(research.subprocess, 'Popen', lambda *a, **k: Process())
    monkeypatch.setattr(research.os, 'killpg', lambda pid, sig: calls.append((pid, sig)))
    report = research.execute(dict(operation='data.list', wall_seconds=1), tmp_path/'artifacts/timeout')
    assert report['status'] == 'TIMED_OUT' and report['exit_code'] == 124
    assert calls == [(123456, research.signal.SIGKILL)]


def test_inputs_cannot_escape_dataset_cache(tmp_path, monkeypatch):
    from minimol.hub import core
    monkeypatch.setattr(core, 'WORKSPACE', tmp_path)
    with pytest.raises(ValueError, match='appropriate local'):
        research.prepare(dict(operation='ml.baseline', parameters={'assembly': '/etc'}), tmp_path/'artifacts/run')
