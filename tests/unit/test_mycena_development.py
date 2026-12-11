import importlib
from pathlib import Path

import pytest


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("prepare_mycena_development_v1")


def fixture_rows():
    return [
        dict(
            record_id=f"CONTIG{g}.{i}",
            taxaonomy=["Fungi", "Mycena"],
            start=i * 4096,
            end=i * 4096 + 98304,
        )
        for g in range(3)
        for i in range(50)
    ]


def test_metadata_selection_has_disjoint_cores_balances_prefixes_and_ignores_row_order(monkeypatch):
    m = load(monkeypatch)
    rows = fixture_rows()
    chosen = m.select_cores(rows, 12)
    assert len(chosen) == 12
    assert {p: sum(x["prefix"] == p for x in chosen) for p in {x["prefix"] for x in chosen}} == {
        f"CONTIG{g}": 4 for g in range(3)
    }
    for i, a in enumerate(chosen):
        assert a["core_offset"] == 40960
        for b in chosen[i + 1 :]:
            if a["prefix"] == b["prefix"]:
                assert a["core_end"] <= b["core_start"] or b["core_end"] <= a["core_start"]
    before = {x["metadata"]["record_id"] for x in chosen}
    assert before == {x["metadata"]["record_id"] for x in m.select_cores(list(reversed(rows)), 12)}


def test_not_enough_disjoint_bases_fails_without_reading_targets(monkeypatch):
    m = load(monkeypatch)
    rows = [
        dict(record_id=f"ONE.{i}", taxaonomy=["Fungi", "Mycena"], start=0, end=98304)
        for i in range(20)
    ]
    with pytest.raises(ValueError, match="nonoverlapping"):
        m.select_cores(rows, 2)


def test_acquisition_refuses_selection_changed_after_freeze(monkeypatch, tmp_path):
    import json

    m = load(monkeypatch)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / "selection.json").write_text(json.dumps(dict(source={})))
    (tmp_path / "protocol.json").write_text(json.dumps(dict(selection_sha256="invalid")))
    monkeypatch.setattr(
        m.urllib.request, "urlopen", lambda *a, **k: pytest.fail("must fail before network")
    )
    with pytest.raises(ValueError, match="frozen selection"):
        m.acquire()


def test_joint_selection_keeps_both_genera_and_allows_transfer_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    m = importlib.import_module("train_gene_multicohort_v5")
    parent = dict(
        coccidioides=dict(macro_f1=0.71, macro_brier=0.09),
        mycena=dict(macro_f1=0.28, macro_brier=0.15),
    )
    broader = dict(
        coccidioides=dict(macro_f1=0.69, macro_brier=0.10),
        mycena=dict(macro_f1=0.50, macro_brier=0.11),
    )
    assert m.joint_key(broader) > m.joint_key(parent)
    with pytest.raises(ValueError, match="both"):
        m.joint_key(dict(coccidioides=parent["coccidioides"]))
