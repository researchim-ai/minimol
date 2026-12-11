import json

import pytest

from minimol import performance as p


def test_expand_preserves_context_and_never_mutates_example():
    payload = dict(context=dict(cell="fixture"), sequences=["ACGT", "GGGG"])
    expanded = p.expand(payload, 5)
    assert expanded["sequences"] == ["ACGT", "GGGG", "ACGT", "GGGG", "ACGT"]
    expanded["context"]["cell"] = "changed"
    assert payload["context"]["cell"] == "fixture"
    assert len(payload["sequences"]) == 2
    for bad in [0, -1, 4097, True, 1.5]:
        with pytest.raises(ValueError):
            p.expand([{}], bad)


def test_measure_keeps_warmups_outside_samples_and_checks_consistency():
    calls = []

    def predict(rows):
        calls.append(len(rows))
        return [dict(value=1.0) for _ in rows]

    result = p.measure(predict, [{}], 3, repeats=5, warmup=2)
    assert calls == [3] * 7
    assert len(result["samples_seconds"]) == 5
    assert result["p95_seconds"] >= result["median_seconds"] > 0
    assert result["rows_per_second_at_median"] == 3 / result["median_seconds"]
    counter = iter(range(10))
    with pytest.raises(ValueError, match="changed"):
        p.measure(lambda rows: [dict(value=next(counter))], [{}], 1, repeats=3, warmup=1)
    with pytest.raises(ValueError, match="row count"):
        p.measure(lambda rows: [], [{}], 1, repeats=3, warmup=1)


def test_quantile_has_explicit_linear_interpolation():
    assert p.quantile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)


def test_run_rejects_bad_protocol_before_creating_output(tmp_path):
    target = tmp_path / "out"
    for options in [
        dict(repeats=2),
        dict(batch_sizes=[0]),
        dict(batch_sizes=[1, 1]),
        dict(warmup=0),
    ]:
        with pytest.raises(ValueError):
            p.run(target, **options)
    assert not target.exists()
    with pytest.raises(ValueError, match="supply"):
        p.run(target)


def test_failed_worker_leaves_a_failed_report_and_cannot_overwrite(tmp_path, monkeypatch):
    job = dict(id="fixture", backend="kit", bundle=str(tmp_path / "bundle"), input=[{}])
    monkeypatch.setattr(p, "jobs_for", lambda *args: [job.copy()])

    def fail(*args, **kwargs):
        raise OSError("unit unavailable worker")

    monkeypatch.setattr(p.subprocess, "run", fail)
    out = tmp_path / "out"
    result = p.run(out)
    assert result["status"] == "FAIL"
    assert result["results"][0]["error_type"] == "OSError"
    assert json.loads((out / "report.json").read_text()) == result
    with pytest.raises(FileExistsError):
        p.run(out)
    assert (out / "manifest.json").is_file()


def test_peak_rss_units_are_whole_process_bytes():
    assert p.rss_bytes() > 0


def test_worker_rejects_changed_code_before_loading_models():
    with pytest.raises(ValueError, match="code changed"):
        p.worker(dict(code_sha256="0" * 64))
