import copy
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from minimol.models.construct_base_corrector import ConstructBaseCorrector
from minimol.models.construct_conditioned_prefix import ConditionedConstructPrefixReg
from minimol.models.construct_prefix import ConstructPrefixReg
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.reg_gated import GatedReg
from minimol.training.construct_conditioned_fit import CachedHead, fit, measure, passes_guards
from minimol.training.construct_feature_store import load_features, seal_features


def test_cache_reuse_checks_order_hashes_shapes_and_no_labels(tmp_path):
    identity = {"source": "fixture", "rows": {"train": 4, "validation": 3}, "order": "fixed"}
    for split, n in identity["rows"].items():
        (tmp_path / split).mkdir()
        np.save(tmp_path / split / "features.npy", np.zeros((n, 576), np.float32))
        np.save(tmp_path / split / "base_mu.npy", np.zeros((n, 3), np.float32))
    manifest = seal_features(tmp_path, identity)
    values, _ = load_features(tmp_path, identity)
    assert not manifest["labels_stored"] and values["train"]["features"].shape == (4, 576)
    with pytest.raises(ValueError, match="identity"):
        load_features(tmp_path, dict(identity, order="changed"))
    with (tmp_path / "train/features.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_features(tmp_path, identity)


def test_cached_head_matches_whole_model_and_counts_include_all_frozen_parameters():
    torch.manual_seed(11)
    prefix = ConstructPrefixReg(
        ConstructRegV2(flanks=["ACGT" * 75, "TGCA" * 75]), GatedReg().encoder
    ).eval()
    with torch.no_grad():
        prefix.correction[-1].weight.normal_(std=0.01)
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (3, 200)), 5).permute(0, 2, 1).float()
    with torch.no_grad():
        base = prefix.base(x)
        features = prefix.prefix_features(x)
    cases = {
        "base_only": (ConstructBaseCorrector(prefix.base), 1884454, 227),
        "plain": (copy.deepcopy(prefix), 2039033, 18563),
        "conditioned": (ConditionedConstructPrefixReg(prefix), 2039129, 18659),
    }
    for kind, (model, total, trainable) in cases.items():
        model.eval()
        head = CachedHead(kind, model)
        assert (
            model.parameter_count == total
            and sum(p.numel() for p in head.parameters()) == trainable
        )
        assert torch.equal(head(features, base), model(x))
    assert torch.equal(cases["plain"][0](x), cases["conditioned"][0](x))


def test_better_mae_does_not_override_strong_or_rmse_guards():
    y = torch.tensor([-0.2, 0.7, 2.5]).repeat_interleave(3)[:, None].repeat(1, 3)
    reference = measure(y + 0.2, y)
    metric = copy.deepcopy(reference)
    metric["mae"] *= 0.9
    metric["strata_mae"]["strong"] *= 1.01
    assert not passes_guards(metric, reference)
    metric = copy.deepcopy(reference)
    metric["rmse"] *= 1.01
    assert not passes_guards(metric, reference)
    assert passes_guards(reference, reference)


def test_fit_records_raw_and_guarded_snapshots_and_exact_update_count():
    torch.manual_seed(11)
    correction = torch.nn.Sequential(
        torch.nn.Linear(576, 32), torch.nn.GELU(), torch.nn.Linear(32, 3)
    )
    torch.nn.init.zeros_(correction[-1].weight)
    torch.nn.init.zeros_(correction[-1].bias)
    head = CachedHead("plain", SimpleNamespace(correction=correction))
    y = torch.tensor([-0.2, 0.7, 2.5]).repeat_interleave(4)[:, None].repeat(1, 3)
    data = {"features": torch.randn(12, 576), "base_mu": y + 0.2, "y": y}
    reference = measure(data["base_mu"], y)
    config = {"epochs": 2, "batch_size": 4, "lr": 0.001, "seed": 11}
    report, raw, guarded = fit(head, data, data, reference, config, time.monotonic() + 120)
    assert report["status"] == "COMPLETED" and report["steps"] == 6
    assert raw["metric"]["mae"] <= report["initial"]["mae"]
    assert guarded is not None and passes_guards(guarded["metric"], reference)
    assert all(v.device.type == "cpu" for v in raw["state"].values())


def test_deadline_cut_never_claims_completed_comparison():
    correction = torch.nn.Sequential(
        torch.nn.Linear(576, 32), torch.nn.GELU(), torch.nn.Linear(32, 3)
    )
    head = CachedHead("plain", SimpleNamespace(correction=correction))
    y = torch.tensor([-0.2, 0.7, 2.5])[:, None].repeat(1, 3)
    data = {"features": torch.zeros(3, 576), "base_mu": y + 0.2, "y": y}
    report, _, _ = fit(
        head,
        data,
        data,
        measure(data["base_mu"], y),
        {"epochs": 2, "batch_size": 3, "lr": 0.001, "seed": 11},
        time.monotonic(),
    )
    assert report["status"] == "INCOMPLETE" and report["steps"] == 0
