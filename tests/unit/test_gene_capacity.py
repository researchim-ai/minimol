import importlib
from pathlib import Path

import pytest
import torch

from minimol.gene_capacity_model import GeneCapacity
from minimol.gene_context_model import GeneContext


def test_extra_capacity_preserves_initial_function_and_receives_learning_signal():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    compact, expanded = GeneContext().eval(), GeneCapacity().eval()
    expanded.load_compact(compact.state_dict())
    assert sum(p.numel() for p in compact.parameters()) == 3855006
    assert sum(p.numel() for p in expanded.parameters()) == 5957278
    x = torch.randint(0, 5, (2, 256))
    with torch.no_grad():
        torch.testing.assert_close(expanded(x), compact(x), atol=0, rtol=0)
    opt = torch.optim.AdamW(expanded.parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad()
        expanded(x).square().mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in expanded.parameters()
        )
        opt.step()
    assert expanded.global_blocks[0].ff.extra[0].weight.grad.abs().sum() > 0
    assert expanded.global_blocks[0].ff.extra[2].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="compact checkpoint"):
        expanded.load_compact({})


def test_discovery_roles_exclude_heldout_and_duplicate_genera(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    m = importlib.import_module("probe_basidio_sources_v7")

    def item(g, prefix):
        return dict(
            status="METADATA_ONLY",
            taxonomy=[["Fungi", "Basidiomycota", g]],
            source_prefixes=[prefix],
        )

    results = [
        item("Mycena", "dev"),
        item("Suillus", "old"),
        item("A", "a"),
        item("B", "b"),
        item("C", "c"),
        item("D", "d"),
        item("D", "d2"),
        item("E", "e"),
    ]
    result = m.assign_roles(results, {"Mycena", "Pseudomassariella"}, {"dev"}, {"Suillus"})
    assert [r["role"] for r in result] == ["EXCLUDED_TAXONOMY_OR_PREFIX_OVERLAP"] * 2 + [
        "train_candidate"
    ] * 3 + [
        "reserved_basidio_assessment_candidate",
        "EXCLUDED_TAXONOMY_OR_PREFIX_OVERLAP",
        "UNASSIGNED_METADATA_ONLY",
    ]


def test_mixed_shard_selection_only_keeps_assigned_input_taxonomy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    m = importlib.import_module("prepare_basidio_v7")
    rows = [
        dict(record_id=f"{g}.{i}", taxaonomy=["Fungi", clade, g], start=i, end=i + 98304)
        for g, clade in [
            ("Other", "Ascomycota"),
            ("Mycena", "Basidiomycota"),
            ("New", "Basidiomycota"),
        ]
        for i in range(10)
    ]
    target = [["Fungi", "Basidiomycota", "New"]]
    indices = m.select_target_indices(rows, target, 6)
    assert len(indices) == 6 and all(rows[i]["record_id"].startswith("New.") for i in indices)
    chosen = {rows[i]["record_id"] for i in indices}
    rows.reverse()
    assert chosen == {rows[i]["record_id"] for i in m.select_target_indices(rows, target, 6)}
