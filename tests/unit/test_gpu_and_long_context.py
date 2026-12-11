import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from minimol import gpu_diagnostics as gpu


@pytest.mark.parametrize(
    "driver,smi,cuda,expected",
    [
        (True, 9, False, "DEVICE_NODES_NOT_VISIBLE"),
        (True, 0, True, "READY"),
        (False, 9, False, "GPU_RUNTIME_UNAVAILABLE_IN_THIS_CONTEXT"),
    ],
)
def test_gpu_probe_separates_context_from_host_failure(
    tmp_path, monkeypatch, driver, smi, cuda, expected
):
    if driver:
        p = tmp_path / "proc/driver/nvidia/version"
        p.parent.mkdir(parents=True)
        p.write_text("unit driver")
    monkeypatch.setattr(
        gpu,
        "command",
        lambda args: (
            dict(exit_code=smi, stdout="", stderr="")
            if args[0] == "nvidia-smi"
            else dict(
                exit_code=0,
                stdout=json.dumps(dict(cuda_available=cuda, device_count=2 if cuda else 0)),
            )
        ),
    )
    r = gpu.probe(tmp_path)
    assert r["status"] == expected
    assert not r["driver_or_system_modified"]
    assert "not proof" in r["interpretation"]


def load_long(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "long_context", scripts / "benchmark_carbon_long_context_v1.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(tmp_path, m):
    short = tmp_path / "short"
    short.mkdir()
    genome = tmp_path / "genome.fna"
    genome.write_text("".join(f">chr{i}\n" + "a" * 200000 + "\n" for i in range(8)))
    candidates = [dict(contig=f"chr{i}", start_zero_based=100000) for i in range(8)]
    selection = tmp_path / "candidate-input-selection.json"
    selection.write_text(json.dumps(dict(rows=candidates)))
    np.savez_compressed(
        short / "inputs.npz", codes=np.zeros((8, 1020), np.uint8), row_indices=np.arange(8)
    )
    p = dict(
        source_genome_sha256={genome.name: m.sha(genome)},
        inputs_sha256=m.sha(short / "inputs.npz"),
        candidate_selection_sha256=m.sha(selection),
    )
    (short / "protocol.json").write_text(json.dumps(p))
    return short, genome, p


def test_long_inputs_preserve_exact_short_core_and_protocol(tmp_path, monkeypatch):
    m = load_long(monkeypatch)
    short, genome, _ = inputs(tmp_path, m)
    out = tmp_path / "long"
    m.prepare(short, genome, out)
    _, p = m.checked(out)
    d = np.load(out / "inputs.npz", allow_pickle=False)
    assert d["codes"].shape == (8, 98304)
    assert not d["codes"][:, 48642:49662].any()
    assert p["rows"][0]["start_zero_based"] == 51358
    with pytest.raises(FileExistsError):
        m.prepare(short, genome, out)
    (out / "inputs.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        m.checked(out)


def test_long_preparation_rejects_coordinate_drift_and_padding(tmp_path, monkeypatch):
    m = load_long(monkeypatch)
    short, genome, p = inputs(tmp_path, m)
    cores = np.zeros((8, 1020), np.uint8)
    cores[0, 500] = 1
    np.savez_compressed(short / "inputs.npz", codes=cores, row_indices=np.arange(8))
    p["inputs_sha256"] = m.sha(short / "inputs.npz")
    (short / "protocol.json").write_text(json.dumps(p))
    with pytest.raises(ValueError, match="alignment"):
        m.prepare(short, genome, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_long_worker_requires_host_cuda_before_creating_outputs(tmp_path, monkeypatch):
    import torch

    m = load_long(monkeypatch)
    short, genome, _ = inputs(tmp_path, m)
    out = tmp_path / "long"
    m.prepare(short, genome, out)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="not exposed"):
        m.run(out, "carbon_a", tmp_path / "model")
    assert not (out / "carbon_a").exists()
