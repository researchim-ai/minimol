import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('reg_runtime', Path(__file__).parents[2]/'scripts/profile_reg_runtime.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_occupied_gpu_deadline_does_not_start_work(monkeypatch):
    monkeypatch.setattr(module, 'gpu_processes', lambda _: [999])
    with pytest.raises(TimeoutError, match='occupied'):
        module.wait_for_gpu('1', 0)


def test_free_gpu_returns_without_sleep(monkeypatch):
    monkeypatch.setattr(module, 'gpu_processes', lambda _: [])
    monkeypatch.setattr(module.time, 'sleep', lambda _: pytest.fail('free GPU should not wait'))
    module.wait_for_gpu('1', 0)


def test_process_query_filters_physical_gpu_uuid(monkeypatch):
    replies = iter(['GPU-b\n', 'GPU-a, 15\nGPU-b, 23\nGPU-b, 42\n'])
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: next(replies))
    assert module.gpu_processes('1') == [23, 42]
