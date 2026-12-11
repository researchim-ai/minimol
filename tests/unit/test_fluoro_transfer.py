"""GFP reference reconstruction, feature accounting and split invariants."""

import numpy as np
import pytest
import torch

from minimol.fluoro_data import reconstruct, role
from minimol.fluoro_model import feature, network


def test_exact_reference_mutation_reconstruction_and_position_set_grouping():
    sequence, positions = reconstruct("ACDEFG", "A1V:E4A")
    assert sequence == "VCDAFG" and positions == (0, 3)
    other, positions2 = reconstruct("ACDEFG", "E4V:A1L")
    assert other == "LCDVFG" and positions2 == positions
    assert role("same-assay", positions) == role("same-assay", positions2)
    for mutation in ["C1A", "A1V:A1G", "A0V", "A1A", "A1X", "A1*", "A7V", "bad"]:
        with pytest.raises(ValueError):
            reconstruct("ACDEFG", mutation)


def test_mutation_features_have_correct_counts_and_known_sites():
    x = feature("ACDEFG", "VCDAFG")
    assert x.shape == (601,) and np.isfinite(x).all()
    assert x[:400].sum() == 2
    np.testing.assert_allclose(x[400:420].sum(), 1)
    np.testing.assert_allclose(x[420:440].sum(), 1)
    assert x[440:456].sum() == 2
    assert x[-5] == 2 and x[-1] == 1
    wt = feature("ACDEFG", "ACDEFG")
    assert wt[:400].sum() == 0 and wt[-5] == 0
    assert not np.array_equal(feature("ACDEFG", "VCDEFG"), feature("ACDEFG", "ACDEFA"))


def test_invalid_sequences_fail_instead_of_truncation_or_imputation():
    for a, b in [("", ""), ("AAA", "AA"), ("AXA", "AAA"), ("AAA", "AA*"), ("A" * 513, "A" * 513)]:
        with pytest.raises(ValueError):
            feature(a, b)


def test_shared_network_size_and_finite_learning_signal():
    torch.manual_seed(11)
    net = network()
    assert sum(p.numel() for p in net.parameters()) == 85377
    x = torch.from_numpy(np.stack([feature("ACDEFG", "VCDEFG"), feature("ACDEFG", "ACDAFG")]))
    y = net(x).squeeze(-1)
    torch.nn.functional.mse_loss(y, torch.tensor([0.1, 0.9])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net[0].weight.grad.abs().sum() > 0


def test_prototype_metadata_inspection_without_tensor_deserialization(tmp_path):
    import json
    from pathlib import Path

    from minimol import fluoro_cli
    from minimol.agent_rna import sha

    weight = tmp_path / "weights.pt"
    weight.write_bytes(b"not a tensor")
    model = dict(
        schema="minimol_fluoro_model_v1",
        parameters=85377,
        runtime_sha256=sha(Path(fluoro_cli.__file__).with_name("fluoro_model.py")),
        references={"example": "ACDEFG"},
        cold_assay="example",
    )
    (tmp_path / "model.json").write_text(json.dumps(model))
    (tmp_path / "quality.json").write_text('{"status":"research prototype"}')
    manifest = dict(
        schema="minimol_fluoro_bundle_v1", files={p.name: sha(p) for p in tmp_path.iterdir()}
    )
    (tmp_path / "bundle_manifest.json").write_text(json.dumps(manifest))
    result = fluoro_cli.inspect(tmp_path)
    assert result["tensor_deserialization"] is False
    assert result["parameters"] == 85377 and result["carbon_required"] is False
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        fluoro_cli.inspect(tmp_path)
