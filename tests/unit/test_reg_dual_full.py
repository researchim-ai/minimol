import json

import numpy as np
import pytest
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.training.reg_dual_full import admission, cache_targets, distill_loss, target_arrays
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_multisource_resume import ReplayStream


def arrays():
    return dict(
        codes=np.array(
            [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 0, 1], [3, 0, 1, 2], [0, 0, 0, 0]], dtype=np.uint8
        ),
        lengths=np.array([4, 3, 4, 2, 4]),
        y=np.full((5, 3), 999.0, dtype=np.float64),
        mask=np.ones((5, 3), bool),
    )


def test_teacher_labels_stay_aligned_and_replay_covers_every_row_twice():
    ar = arrays()
    target = np.repeat(np.arange(5, dtype=np.float32)[:, None], 3, axis=1)
    selected = target_arrays(ar, target)
    assert np.array_equal(ar["y"], np.full((5, 3), 999.0))
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    loader = grouped_loader(selected, scaler, batch_size=2, shuffle=True, seed=11)
    stream = ReplayStream(loader)
    first = next(stream)
    state = stream.state_dict()
    rest = [next(stream)["y_raw"].clone() for _ in range(2 * len(loader) - 1)]
    restored = ReplayStream(grouped_loader(selected, scaler, batch_size=2, shuffle=True, seed=11))
    restored.load_state_dict(state)
    replay = [next(restored)["y_raw"] for _ in range(2 * len(loader) - 1)]
    assert all(torch.equal(a, b) for a, b in zip(rest, replay, strict=True))
    seen = torch.cat([first["y_raw"], *rest])[:, 0].tolist()
    assert sorted(seen) == sorted(list(range(5)) * 2)
    with pytest.raises(ValueError, match="FP32"):
        target_arrays(ar, target.astype(np.float64))


def test_teacher_target_has_no_gradient_and_missing_assays_rejected():
    mu = torch.zeros(2, 3, requires_grad=True)
    y = torch.ones(2, 3, requires_grad=True)
    batch = dict(y_raw=y, y_mask=torch.ones(2, 3))
    loss = distill_loss(mu, batch)
    loss.backward()
    assert mu.grad is not None and y.grad is None
    batch["y_mask"][0, 0] = 0
    with pytest.raises(ValueError, match="complete"):
        distill_loss(mu, batch)


def test_partial_teacher_cache_resumes_at_verified_row_offset(tmp_path):
    ar = arrays()
    scaler = LabelScaler().fit(ar["y"], ar["mask"])

    class Point(nn.Module):
        def forward(self, x, pad_mask=None):
            valid = torch.ones(x.shape[0], x.shape[2]) if pad_mask is None else pad_mask
            return (x[:, :3] * valid[:, None]).sum(-1)

    model = Point().eval()
    full = cache_targets(
        model, ar, scaler, torch.device("cpu"), 2, tmp_path, "recipe", float("inf")
    )
    expected = np.array(full)
    (tmp_path / "train_teacher.npy").unlink()
    partial = np.lib.format.open_memmap(
        tmp_path / "train_teacher.partial.npy", mode="w+", shape=(5, 3), dtype=np.float32
    )
    partial[:] = np.nan
    partial[:2] = expected[:2]
    partial.flush()
    del partial
    (tmp_path / "teacher_cursor.json").write_text(
        json.dumps(dict(identity="recipe", rows=2, total_rows=5))
    )
    resumed = cache_targets(
        model, ar, scaler, torch.device("cpu"), 2, tmp_path, "recipe", float("inf")
    )
    np.testing.assert_array_equal(resumed, expected)
    with (tmp_path / "train_teacher.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        cache_targets(model, ar, scaler, torch.device("cpu"), 2, tmp_path, "recipe", float("inf"))


def test_admission_keeps_whole_horizon_and_rejects_memory_or_time_overruns():
    config = dict(memory_cap_gib=22, epochs=2)
    train = [
        dict(
            status="PASS",
            batch_size=512,
            mean_update_seconds=0.1,
            examples_per_second=5120,
            peak_bytes=20 * 1024**3,
        )
    ]
    infer = [
        dict(
            status="PASS",
            batch_size=1024,
            mean_batch_seconds=0.1,
            examples_per_second=10240,
            peak_bytes=5 * 1024**3,
        )
    ]
    decision = admission(train, infer, config, 627661, 1800)
    assert (
        decision["status"] == "PASS"
        and decision["epochs"] == 2
        and decision["full_train_rows"] == 627661
    )
    assert not decision["horizon_cut"]
    assert admission(train, infer, config, 627661, 100)["status"] == "NOT_ADMITTED"
    train[0]["peak_bytes"] = 23 * 1024**3
    assert admission(train, infer, config, 627661, 1800)["status"] == "NOT_ADMITTED"
