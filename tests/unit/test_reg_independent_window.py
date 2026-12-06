import numpy as np
import pytest
import torch

from minimol.models.reg_construct_window import WindowConstructReg
from minimol.tracking import sha256_file
from minimol.training.reg_independent_window import fresh_model


def test_every_insert_length_is_intact_and_whole_construct_rc_commutes():
    model = WindowConstructReg(flanks=["A" * 300, "T" * 300], window_bp=320).eval()
    lengths = torch.arange(1, 201)
    mask = torch.arange(200)[None] < lengths[:, None]
    x = torch.zeros(200, 5, 200)
    x[:, 1] = 1
    full = model.construct(x, mask)
    window = model.crop_construct(full)
    assert window.shape == (200, 6, 320)
    assert torch.equal(window[:, 5].sum(1).long(), lengths)
    for i, n in enumerate(lengths.tolist()):
        torch.testing.assert_close(window[i, :5, window[i, 5].bool()], x[i, :, :n], atol=0, rtol=0)
    reversed_window = model.crop_construct(model.reverse_construct(full))
    assert torch.equal(reversed_window, window[:, [3, 2, 1, 0, 4, 5]].flip(-1))
    assert model.parameter_count == 1884227
    with pytest.raises(ValueError, match="even reporter"):
        WindowConstructReg(flanks=["A" * 300, "T" * 300], window_bp=199)


def test_window_expert_initialization_does_not_copy_context_learned_weights(tmp_path):
    path = tmp_path / "context.pt"
    left, right = torch.zeros(5, 300), torch.zeros(5, 300)
    left[0] = 1
    right[3] = 1

    def save(value):
        torch.save(
            dict(
                model_state={
                    "construct.left": left,
                    "construct.right": right,
                    "construct.stem.0.weight": torch.full((128, 6, 19), value),
                }
            ),
            path,
        )

    ar = dict(y=np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]), mask=np.ones((2, 3), bool))
    config = dict(seed=29, window_bp=320, assay_context_checkpoint=str(path))
    save(41.0)
    config["assay_context_sha256"] = sha256_file(path)
    first, _ = fresh_model(config, ar, torch.device("cpu"))
    save(-9.0)
    config["assay_context_sha256"] = sha256_file(path)
    second, _ = fresh_model(config, ar, torch.device("cpu"))
    assert all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    assert first.window_bp == 320


def test_smallest_batch_on_throughput_plateau_is_selected():
    from minimol.training.reg_independent_window import admit

    cases = [
        dict(
            status="PASS",
            batch_size=256,
            mean_update_seconds=0.01,
            examples_per_second=25600,
            peak_bytes=1024**3,
        ),
        dict(
            status="PASS",
            batch_size=512,
            mean_update_seconds=0.0195,
            examples_per_second=26256,
            peak_bytes=2 * 1024**3,
        ),
    ]
    result = admit(
        cases, 10000, 0.0, dict(epochs=60, minimum_epochs=16, patience=12, memory_cap_gib=22), 1000
    )
    assert result["status"] == "PASS" and result["batch_size"] == 256 and not result["horizon_cut"]


def test_window_metadata_restores_native_inference_geometry(tmp_path):
    from minimol.reg_independent_window_runtime import load_independent

    model = WindowConstructReg(flanks=["A" * 300, "T" * 300], window_bp=320).eval()
    path = tmp_path / "expert.pt"
    meta = dict(
        model_family="own_independent_window_v1",
        parameters=1884227,
        window_bp=320,
        learned_weights_copied=False,
        foreign_teacher_targets_used=False,
        foreign_model_loaded=False,
        clean_from_scratch=True,
        test_labels_used=False,
        full_training_completed=True,
    )
    torch.save(dict(model_state=model.state_dict(), metadata=meta), path)
    loaded, _ = load_independent(path, sha256_file(path))
    assert loaded.window_bp == 320
    x = torch.zeros(2, 5, 200)
    x[:, 0] = 1
    mask = torch.arange(200)[None] < torch.tensor([200, 73])[:, None]
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), loaded(x, mask), atol=0, rtol=0)
