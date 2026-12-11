import importlib
from pathlib import Path

import numpy as np
import pytest


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("audit_mycena_reference_v2")


def feature(start, end, strand, phase, **extra):
    return dict(
        seqid="unit",
        start=start,
        end=end,
        strand=strand,
        phase=phase,
        exception=False,
        partial=False,
        table=1,
        **extra,
    )


def test_spliced_codon_positions_continue_on_both_strands(monkeypatch):
    m = load(monkeypatch)
    plus = [feature(10, 14, "+", 0), feature(20, 25, "+", 2)]
    minus = [feature(20, 24, "-", 0), feature(10, 15, "-", 2)]
    for fragments in [plus, minus]:
        assert m.chain_valid(fragments)
        values = []
        for f in fragments:
            x = m.phase_values(f["start"], f["end"], f["strand"], f["phase"], f["start"], f["end"])
            values.extend(x.tolist() if f["strand"] == "+" else x[::-1].tolist())
        assert values == [1, 2, 3] * 3
    np.testing.assert_array_equal(m.phase_values(10, 15, "+", 2, 12, 15), [1, 2, 3])
    np.testing.assert_array_equal(m.phase_values(10, 15, "-", 1, 10, 15), [1, 3, 2, 1, 3])


def test_local_phase_does_not_assert_partial_transcript_is_complete(monkeypatch):
    m = load(monkeypatch)
    first, second = feature(10, 14, "+", 0), feature(20, 25, "+", 2)
    first["partial"] = True
    assert m.chain_valid([first, second])  # local phases remain specified
    second["phase"] = 1
    assert not m.chain_valid([first, second])
    second["phase"], second["exception"] = 2, True
    assert not m.chain_valid([first, second])
    with pytest.raises(ValueError):
        m.phase_values(10, 15, "+", 3, 10, 15)


def test_conflicting_isoforms_stay_ignored(monkeypatch):
    m = load(monkeypatch)
    existing = np.array([0, 1, 2, 255], np.uint8)
    incoming = np.array([3, 1, 1, 2], np.uint8)
    result = m.merge_phase(existing, incoming)
    np.testing.assert_array_equal(result, [3, 1, 255, 255])
    np.testing.assert_array_equal(m.merge_phase(result, incoming), result)
