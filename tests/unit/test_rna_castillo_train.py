import numpy as np
import pytest
import torch

from minimol import research_rna_castillo_fast as fast
from minimol import research_rna_castillo_models as base


@pytest.mark.parametrize("family", base.FAMILIES)
@pytest.mark.parametrize("length", [25, 50])
def test_bucket_outputs_and_gradients_match_masked_model(family, length):
    torch.set_num_threads(1)
    slow = base.build(family, 11).eval()
    model = fast.build(family, 11).eval()
    model.load_state_dict(slow.state_dict())
    torch.manual_seed(29)
    original = torch.rand(2, 4, 50, requires_grad=True)
    mask = torch.zeros(2, 1, 50, dtype=torch.bool)
    mask[:, :, -length:] = True
    cropped = original.detach()[:, :, -length:].clone().requires_grad_()
    y = slow(original, mask)
    other = model.bucket(cropped)
    torch.testing.assert_close(y, other, atol=2e-6, rtol=1e-5)
    y.sum().backward()
    other.sum().backward()
    torch.testing.assert_close(original.grad[:, :, -length:], cropped.grad, atol=2e-5, rtol=2e-4)
    for (name, a), (othername, b) in zip(
        slow.named_parameters(), model.named_parameters(), strict=True
    ):
        assert name == othername
        torch.testing.assert_close(a.grad, b.grad, atol=3e-5, rtol=3e-4)
    assert torch.all(original.grad[:, :, : 50 - length] == 0)


def test_models_are_fresh_without_old_checkpoint_import(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("old model weights imported")

    monkeypatch.setattr(torch, "load", forbidden)
    for family, count in [("gated37k", 37153), ("reference475k", 474681)]:
        model = fast.build(family, 11)
        assert sum(p.numel() for p in model.parameters()) == count
        same = fast.build(family, 11)
        for a, b in zip(model.parameters(), same.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_encoder_keeps_exact_directional_bases_and_validates_lengths():
    x, mask = base.encode(["ACGTA" * 5, "GT" * 25])
    assert x.shape == (2, 4, 50)
    assert mask.sum((1, 2)).tolist() == [25, 50]
    assert not x[0, :, :25].any()
    np.testing.assert_array_equal(x.sum(1), mask[:, 0])
    for bad in ["A" * 24, "A" * 26, "N" * 25, "a" * 50]:
        with pytest.raises(ValueError):
            base.encode([bad])


def test_training_buckets_cover_each_row_once_without_mixing_lengths():
    from minimol.research_rna_castillo_train import batches

    lengths = np.array([25, 50] * 13 + [50])
    plan = batches(lengths, 11, 1, 4)
    np.testing.assert_array_equal(np.sort(np.concatenate(plan)), np.arange(len(lengths)))
    assert all(len(set(lengths[ids])) == 1 and len(ids) <= 4 for ids in plan)
    assert [ids.tolist() for ids in plan] == [ids.tolist() for ids in batches(lengths, 11, 1, 4)]
    assert [ids.tolist() for ids in plan] != [ids.tolist() for ids in batches(lengths, 11, 2, 4)]


@pytest.mark.parametrize("family", base.FAMILIES)
@pytest.mark.parametrize("stop_steps", [3, 9])
def test_mid_epoch_checkpoint_resume_preserves_dropout_and_all_updates(
    family, stop_steps, tmp_path
):
    import copy

    import pandas as pd

    from minimol.research_rna_castillo_train import arrays, atomic_checkpoint, fit_chunk

    torch.set_num_threads(1)
    frame = pd.DataFrame(
        dict(
            sequence=["ACGTA" * 5, "CG" * 25, "CATGC" * 5, "GA" * 25] * 3,
            value=np.linspace(0.1, 2.4, 12),
            cohort=["n25", "n50"] * 6,
        )
    )
    x, lengths = arrays(frame, "cpu")
    y = torch.tensor(frame.value.to_numpy(), dtype=torch.float32)
    state = dict(mean=0.0, scale=1.0)

    def fresh():
        net = fast.build(family, 11)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        progress = dict(
            epoch=1,
            next_batch=0,
            optimizer_steps=0,
            best_mae=float("inf"),
            best_epoch=0,
            best_state=None,
            history=[],
        )
        return net, opt, progress

    def fit(net, opt, progress, steps=None):
        return fit_chunk(
            net,
            opt,
            x,
            lengths,
            y,
            (frame, x, lengths),
            state,
            11,
            2,
            2,
            progress,
            60,
            max_steps=steps,
        )[0]

    full, full_opt, full_progress = fresh()
    assert fit(full, full_opt, full_progress)
    part, opt, progress = fresh()
    assert not fit(part, opt, progress, stop_steps)
    assert progress["next_batch"] == 3 and progress["epoch"] == 1 + stop_steps // 6
    path = tmp_path / "checkpoint.pt"
    atomic_checkpoint(
        path,
        dict(
            model=part.state_dict(),
            optimizer=opt.state_dict(),
            progress=progress,
            rng=torch.get_rng_state(),
        ),
    )
    ck = torch.load(path, weights_only=True)
    resumed, opt, _ = fresh()
    resumed.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    progress = copy.deepcopy(ck["progress"])
    torch.set_rng_state(ck["rng"])
    assert fit(resumed, opt, progress)
    assert progress["history"] == full_progress["history"]
    assert progress["optimizer_steps"] == full_progress["optimizer_steps"] == 12
    assert progress["best_epoch"] == full_progress["best_epoch"]
    for key, tensor in full.state_dict().items():
        torch.testing.assert_close(tensor, resumed.state_dict()[key], atol=0, rtol=0)
        torch.testing.assert_close(
            full_progress["best_state"][key], progress["best_state"][key], atol=0, rtol=0
        )


def test_agent_training_selects_only_gpu0_and_deterministic_workspace(tmp_path, monkeypatch):
    from minimol import research, research_rights
    from minimol.hub import core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    monkeypatch.setattr(research, "WORKSPACE", tmp_path)
    monkeypatch.setattr(research_rights, "preflight", lambda *a: None)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/train.json").write_text("{}")
    captured = {}

    class Process:
        def wait(self, timeout=None):
            return 0

    def popen(argv, **kwargs):
        captured.update(argv=argv, env=kwargs["env"])
        return Process()

    monkeypatch.setattr(research.subprocess, "Popen", popen)
    request = dict(
        operation="rna.castillo.train",
        parameters=dict(config="configs/train.json", family="gated37k", seed="11", device="cuda:0"),
        wall_seconds=300,
    )
    r = research.execute(request, tmp_path / "artifacts/fit")
    assert r["device"] == "cuda:0"
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert captured["env"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert captured["argv"][1:3] == ["-m", "minimol.research_rna_castillo_train"]
    request["parameters"]["device"] = "cuda:1"
    with pytest.raises(ValueError, match="GPU0"):
        research.prepare(request, tmp_path / "artifacts/rejected")


def test_reserved_decoder_only_decodes_selected_rows(tmp_path, monkeypatch):
    import pandas as pd

    from minimol import research_rna_castillo_fresh_eval as evaluation

    pd.DataFrame(dict(UTR=["C" * 25, "A" * 25], MRL_avg=["TRAIN_SENTINEL", "2.5"])).to_csv(
        tmp_path / "Fig_S13.csv", index=False
    )
    pd.DataFrame(dict(UTR=["A" * 50, "C" * 50], MRL=["3.5", "TRANSFER_SENTINEL"])).to_csv(
        tmp_path / "Fig_S14.csv", index=False
    )
    frame = pd.DataFrame(
        dict(cohort=["n50", "n25"], source_row=[0, 1], sequence=["A" * 50, "A" * 25])
    )
    original = pd.to_numeric
    observed = []

    def numeric(series, *a, **k):
        observed.extend(series.tolist())
        return original(series, *a, **k)

    monkeypatch.setattr(pd, "to_numeric", numeric)
    np.testing.assert_array_equal(evaluation.decode_reserved(tmp_path, frame), [3.5, 2.5])
    assert sorted(observed) == ["2.5", "3.5"]
    frame.loc[0, "sequence"] = "T" * 50
    with pytest.raises(ValueError, match="alignment"):
        evaluation.decode_reserved(tmp_path, frame)


def test_reserved_scores_preserve_every_seed_and_primary_cohort():
    import pandas as pd

    from minimol.research_rna_castillo_fresh_eval import score

    frame = pd.DataFrame(
        dict(cohort=["n25"] * 8 + ["n50"] * 8, group_id=[f"g{i}" for i in range(16)])
    )
    y = np.linspace(1.0, 3.0, 16)
    pred = {
        f"{family}_{seed}": y + error
        for family, error in [("gated37k", 0.1), ("reference475k", 0.3)]
        for seed in [11, 29, 47]
    }
    pred.update(gated37k_ensemble=y + 0.1, reference475k_ensemble=y + 0.3)
    result = score(frame, pred, y)
    for cohort in ["n25", "n50"]:
        assert result[cohort]["superiority_supported"]
        assert result[cohort]["all_seed_pairs_lower_mae"]
        assert len(result[cohort]["metrics"]) == 8
        assert result[cohort]["ensemble_mae_delta"]["delta"] == pytest.approx(-0.2)
    y[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        score(frame, pred, y)


@pytest.mark.parametrize("length", [25, 50])
def test_native_inference_graph_matches_trained_model(length):
    from minimol.rna_castillo_inference import Network

    torch.set_num_threads(1)
    original = fast.build("gated37k", 11).eval()
    native = Network().eval()
    native.load_state_dict(original.state_dict())
    x = torch.randn(4, 4, length)
    torch.testing.assert_close(original.bucket(x), native(x), atol=2e-6, rtol=1e-5)
    assert sum(p.numel() for p in native.parameters()) == 37153


def test_native_input_requires_exact_assay_and_directional_lengths():
    from minimol.rna_castillo_inference import CONTEXT, validate

    assert validate(dict(context=CONTEXT, sequences=["A" * 25, "C" * 50])) == ["A" * 25, "C" * 50]
    for bad in ["A" * 24, "A" * 51, "U" * 25, "a" * 25, "N" * 50, True]:
        with pytest.raises(ValueError):
            validate(dict(context=CONTEXT, sequences=[bad]))
    for field in CONTEXT:
        with pytest.raises(ValueError, match="context"):
            validate(dict(context={**CONTEXT, field: "different"}, sequences=["A" * 25]))
