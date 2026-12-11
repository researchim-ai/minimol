import numpy as np
import pytest
import torch

from minimol.stability_candidates import (
    additive_network,
    residual_network,
    select_candidate,
    site_features,
)


def test_separate_sites_preserve_double_contexts():
    ref = "ACDEFGHIK"
    one, m1 = site_features(ref, "VCDEFGHIK")
    two, m2 = site_features(ref, "ACDEFGHIR")
    both, mask = site_features(ref, "VCDEFGHIR")
    np.testing.assert_array_equal(both[0], one[0])
    np.testing.assert_array_equal(both[1], two[0])
    assert m1.sum() == m2.sum() == 1 and mask.sum() == 2
    assert np.abs(both).max() <= 1


def test_additive_architecture_sums_and_wt_zero():
    torch.manual_seed(11)
    model = additive_network().eval()
    rows = [
        site_features("ACDEFGHIK", seq)
        for seq in ["ACDEFGHIK", "VCDEFGHIK", "ACDEFGHIR", "VCDEFGHIR"]
    ]
    x = torch.from_numpy(np.stack([v[0] for v in rows]))
    mask = torch.from_numpy(np.stack([v[1] for v in rows]))
    with torch.inference_mode():
        y = model(x, mask)
        permuted = model(x.flip(1), mask.flip(1))
    assert y[0] == 0
    assert float(y[3]) == pytest.approx(float(y[1] + y[2]), abs=1e-7)
    torch.testing.assert_close(y, permuted)
    assert sum(p.numel() for p in model.parameters()) == 31745


@pytest.mark.parametrize(
    "reference,variant", [("ACD", "AC"), ("ACD", "AXD"), ("ACDE", "VVVE"), ("", "")]
)
def test_invalid_or_unsupported_variant_rejected(reference, variant):
    with pytest.raises(ValueError):
        site_features(reference, variant)


def test_residual_starts_exactly_at_ridge():
    model = residual_network().eval()
    with torch.inference_mode():
        y = model(torch.ones(8, 601))
    assert torch.count_nonzero(y) == 0


def test_candidate_gate_considers_both_metrics_and_only_means():
    ridge = dict(macro_mae=0.7, macro_spearman=0.57)
    reports = {
        "bad_mean": dict(macro_mae=0.6, macro_spearman=0.5),
        "ok_mean": dict(macro_mae=0.69, macro_spearman=0.565),
        "lucky_seed11": dict(macro_mae=0.1, macro_spearman=0.9),
    }
    assert select_candidate(reports, ridge) == "ok_mean"
    assert select_candidate({"bad_mean": reports["bad_mean"]}, ridge) is None


@pytest.fixture
def native_bundle(tmp_path):
    import json

    from minimol import stability_candidate_inference as inference
    from minimol.agent_rna import sha

    report = dict(
        schema="minimol_stability_candidates_v1",
        test_assessed=False,
        train_scales=dict(additive=2, residual=2),
        neural_parameters=dict(additive=31745, residual=85377),
        linear_parameters=602,
    )
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "completion.json").write_text(json.dumps(dict(status="COMPLETED_DEVELOPMENT_ONLY")))
    for arm, factory in [("additive", additive_network), ("residual", residual_network)]:
        model = factory()
        for p in model.parameters():
            p.data.zero_()
        for seed in [11, 29, 47]:
            torch.save(model.state_dict(), tmp_path / f"{arm}_seed{seed}.pt")
    np.savez(
        tmp_path / "ridge.npz",
        coefficient=np.zeros(601),
        intercept=np.asarray(5),
        mean=np.zeros(601),
        scale=np.ones(601),
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(files={p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}))
    )
    (tmp_path / "inference.json").write_text(
        json.dumps(
            dict(
                schema="minimol_stability_candidate_inference_v1",
                inference_runtime_sha256=sha(inference.__file__),
                manifest_sha256=sha(tmp_path / "manifest.json"),
                runtime_sha256={},
                seeds=[11, 29, 47],
                output_units="processed stability score",
            )
        )
    )
    return tmp_path


def test_native_profiles_and_actual_shared_linear_size(native_bundle):
    from minimol.stability_candidate_inference import predict

    ref = "ACDEFGHIKLMNPQRSTVWY" * 2
    rows = [dict(id="variant", reference=ref, variant="V" + ref[1:])]
    for profile, score, size in [
        ("additive-seed11", 0, 31745),
        ("additive-mean", 0, 95235),
        ("residual-seed11", 5, 85979),
        ("residual-mean", 5, 256733),
    ]:
        result = predict(native_bundle, rows, profile)[0]
        assert result["stability_score"] == score
        assert result["evaluated_parameters"] == size
        assert result["research_only"] and not result["test_assessed"]
        assert not result["disagreement_is_calibrated_uncertainty"]


def test_native_rejects_out_of_scope_lengths_and_profiles(native_bundle):
    from minimol.stability_candidate_inference import predict

    with pytest.raises(ValueError, match="length"):
        predict(native_bundle, [dict(id="x", reference="ACD", variant="VCD")])
    with pytest.raises(ValueError, match="profile"):
        predict(
            native_bundle,
            [dict(id="x", reference="A" * 40, variant="V" + "A" * 39)],
            "best_test_seed",
        )


def test_native_changed_weights_refused(native_bundle):
    from minimol.stability_candidate_inference import predict

    (native_bundle / "additive_seed11.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload changed"):
        predict(native_bundle, [dict(id="x", reference="A" * 40, variant="V" + "A" * 39)])
