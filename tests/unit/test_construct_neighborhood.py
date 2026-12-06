import time

import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.training import construct_neighborhood_finish as engine
from minimol.training.checkpoint import save_checkpoint


def test_ema_time_constant_is_independent_of_batch_and_short_final_batch():
    assert engine.ema_decay(512) == pytest.approx(0.999**4)
    assert engine.ema_decay(128) ** 4 == pytest.approx(engine.ema_decay(512))
    assert engine.ema_decay(32) > engine.ema_decay(512)


def test_fast_finish_interruption_restores_all_states_and_best_export(tmp_path, monkeypatch):
    rng = np.random.default_rng(9)
    ar = {
        "codes": rng.integers(0, 5, (4, 200), dtype=np.uint8),
        "lengths": np.full(4, 200, np.int32),
        "y": rng.normal(size=(4, 3)).astype(np.float32),
        "mask": np.ones((4, 3), bool),
        "sequence_hash": np.array(["a", "b", "c", "d"]),
        "locus_group": np.array(["a", "b", "c", "d"]),
    }
    ar["teacher_mu"] = ar["y"] * 0.5
    ar["mutant_codes"] = ar["codes"].copy()
    ar["mutant_codes"][:, 0] = (ar["mutant_codes"][:, 0] + 1) % 4
    ar["mutation_count"] = np.ones(4, dtype=np.int32)
    ar["mutant_teacher_mu"] = ar["teacher_mu"] + 0.1
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    flanks = ["ACGT" * 75, "TGCA" * 75]
    source = tmp_path / "source.pt"
    save_checkpoint(
        source,
        ConstructRegV2(flanks=flanks),
        None,
        {"scaler": scaler.state_dict(), "test_labels_used": False},
    )
    config = {
        "augmentation_probability": 0.5,
        "source": str(source),
        "flanks": flanks,
        "device": "cpu",
        "seed": 11,
        "epochs": 2,
        "batch_size": 2,
        "lr": 3e-5,
        "precision": "fp32",
        "save_steps": 1,
        "patience": 3,
        "reference": {
            "mae": 1.0,
            "per_cell_mae": [1.0] * 3,
            "strata_mae": dict.fromkeys(["weak", "moderate", "strong"], 1.0),
        },
        "validation_target": 0.0,
    }
    arrays = {"train": ar, "validation": ar}
    direct = tmp_path / "direct"
    a = engine.refine(config, arrays, direct, time.monotonic() + 180)
    original = engine.save_resume

    class Interrupted(Exception):
        pass

    def stop(*args):
        original(*args)
        raise Interrupted()

    resumed = tmp_path / "resumed"
    monkeypatch.setattr(engine, "save_resume", stop)
    with pytest.raises(Interrupted):
        engine.refine(config, arrays, resumed, time.monotonic() + 180)
    monkeypatch.setattr(engine, "save_resume", original)
    b = engine.refine(config, arrays, resumed, time.monotonic() + 180)
    assert a["best"] == b["best"] and b["steps"] == 4
    x = torch.load(direct / "resume.pt", weights_only=False)["model_state"]
    y = torch.load(resumed / "resume.pt", weights_only=False)["model_state"]
    assert all(torch.equal(x[k], y[k]) for k in x)
    assert b["best"]["mae"] <= b["initial"]["mae"]
    assert not b["test_labels_opened"] and not b["three_seed_confirmation"]


def test_mutations_are_deterministic_real_substitutions_and_preserve_padding_and_ns():
    from minimol.training.construct_neighborhood import mutate_train

    codes = np.array([[0, 1, 2, 3, 4, 4], [4, 4, 4, 4, 4, 4], [3, 2, 1, 0, 4, 4]], dtype=np.uint8)
    lengths = np.array([4, 3, 4])
    a, counts, audit = mutate_train(codes, lengths, set(), seed=11)
    b, other, _ = mutate_train(codes, lengths, set(), seed=11)
    assert np.array_equal(a, b) and np.array_equal(counts, other)
    assert counts.tolist() == [1, 0, 1] and audit["no_mutable_bases"] == 1
    for i, n in enumerate(lengths):
        assert np.array_equal(a[i, n:], codes[i, n:])
        assert int((a[i, :n] != codes[i, :n]).sum()) == counts[i]


def test_collision_with_held_input_or_rc_is_rejected():
    from minimol.training.construct_neighborhood import SYMBOLS, canonical_hash, mutate_train

    codes = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    lengths = np.array([4])
    first, _, _ = mutate_train(codes, lengths, set(), seed=22)
    text = SYMBOLS[first[0]].tobytes()
    blocked = {canonical_hash(text)}
    second, counts, audit = mutate_train(codes, lengths, blocked, seed=22)
    assert canonical_hash("ACGT") == canonical_hash("ACGT")
    assert canonical_hash("AAAC") == canonical_hash("GTTT")
    assert np.array_equal(second, codes) and counts[0] == 0
    assert audit["collision_rejected"] == 1


def test_surrogate_only_batch_has_no_experimental_gradient():
    from minimol.training.construct_neighborhood import objective

    mu = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    batch = {
        "teacher_mu": torch.ones(1, 3),
        "teacher_mask": torch.ones(1, 3),
        "y_raw": torch.full((1, 3), float("nan")),
        "y_mask": torch.zeros(1, 3),
    }
    loss = objective(mu, batch)
    loss.backward()
    assert float(loss) == pytest.approx(1.0)
    assert torch.allclose(mu.grad, torch.full((1, 3), -2 / 3))


def test_clean_objective_matches_previous_teacher_regression():
    from minimol.training.construct_neighborhood import objective
    from minimol.training.construct_teacher_objective import objective as old

    mu = torch.tensor([[0.4, 0.5, -0.1]], requires_grad=True)
    batch = {
        "teacher_mu": torch.ones(1, 3),
        "teacher_mask": torch.ones(1, 3),
        "y_raw": torch.zeros(1, 3),
        "y_mask": torch.ones(1, 3),
    }
    assert torch.equal(objective(mu, batch), old(mu, batch))


def test_loader_never_reuses_original_measurements_on_mutants_or_changes_parent_order():
    from minimol.training.construct_distillation import teacher_loader
    from minimol.training.construct_neighborhood import mixed_loader

    ar = {
        "codes": np.zeros((8, 200), np.uint8),
        "lengths": np.full(8, 200, np.int32),
        "y": np.arange(24, dtype=np.float32).reshape(8, 3),
        "mask": np.ones((8, 3), bool),
        "teacher_mu": np.arange(24, dtype=np.float32).reshape(8, 3) / 2,
        "mutant_codes": np.ones((8, 200), np.uint8),
        "mutation_count": np.ones(8, np.int32),
        "mutant_teacher_mu": np.full((8, 3), 99.0, np.float32),
    }
    scaler = LabelScaler().fit(ar["y"], ar["mask"])
    clean = teacher_loader(ar, scaler, 2, 11)
    augmented = mixed_loader(ar, scaler, 2, 11, 1.0)
    before = ar["y"].copy()
    for _ in range(2):
        for a, b in zip(clean, augmented, strict=True):
            assert b["augmented"].all() and not b["y_mask"].any() and not b["y_raw"].any()
            expected_ids = (a["teacher_mu"][:, 0] * 2 / 3).long()
            assert torch.equal(b["parent_index"], expected_ids)
            assert b["x"][:, 1].all() and (b["teacher_mu"] == 99).all()
    assert np.array_equal(ar["y"], before)


def test_assessment_accepts_real_previous_schema_and_rejects_incomplete():
    import copy
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "neighborhood_run", "scripts/run_construct_neighborhood.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = Path("artifacts/reg_construct_teacher_regression_v1/report.json")
    if not path.exists():
        pytest.skip("local report-schema preflight")
    previous = json.loads(path.read_text())
    fit = copy.deepcopy(previous["fit"])
    assert module.assess(fit, previous) == (True, False)
    fit["best"]["mae"] = 0.38
    assert module.assess(fit, previous) == (True, True)
    fit["steps"] -= 1
    assert module.assess(fit, previous)[0] is False


def test_worker_report_assembly_without_gpu_or_teacher_generation(tmp_path, monkeypatch):
    import copy
    import importlib.util
    import json
    import shutil
    from pathlib import Path

    previous = Path("artifacts/reg_construct_teacher_regression_v1")
    if not (previous / "report.json").exists():
        pytest.skip("local artifact-backed preflight")
    spec = importlib.util.spec_from_file_location(
        "neighborhood_worker", "scripts/run_construct_neighborhood.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    (tmp_path / "execution").mkdir()
    (tmp_path / "execution/status.json").write_text(json.dumps({"elapsed_seconds": 0.0}))
    folder = tmp_path / "neighborhood"
    folder.mkdir()
    np.save(folder / "codes.npy", np.zeros((4, 200), np.uint8))
    np.save(folder / "mutation_count.npy", np.ones(4, np.int32))
    np.save(folder / "teacher_mu.npy", np.zeros((4, 3), np.float32))
    (folder / "manifest.json").write_text("{}")
    monkeypatch.setattr(module, "prepare", lambda *args: {"preflight": True})
    from minimol.training import construct_neighborhood_finish, reg_author_split_data

    with np.load(previous / "fit/validation_predictions.npz") as val:
        arrays = {
            "train": {"y": np.zeros((4, 3))},
            "validation": {k: val[k].copy() for k in ["y", "locus_group"]},
        }
    monkeypatch.setattr(reg_author_split_data, "load_author_cache", lambda *args: ({}, arrays))

    def fake_refine(config, arrays, out, deadline):
        out.mkdir()
        shutil.copyfile(
            previous / "fit/validation_predictions.npz", out / "validation_predictions.npz"
        )
        return copy.deepcopy(json.loads((previous / "report.json").read_text())["fit"])

    monkeypatch.setattr(construct_neighborhood_finish, "refine", fake_refine)
    config = json.loads(Path("configs/evaluation/reg_construct_neighborhood_v1.json").read_text())
    module.worker(config)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "NO_GO_PILOT"
    assert report["new_experimental_labels"] == 0 and not report["test_labels_opened"]
    assert report["test_inputs_read_only_for_exclusion"]
    assert not report["automatic_follow_on"]
