"""Independent TRAIN-only OOF metric, component membership and checkpoint replay."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.lab_runtime import numeric_predict
from minimol.stability_candidates import additive_network, site_features


def run():
    config = Path("configs/research/stability_cv_v1.json")
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen CV inputs/runtime changed")
    root = Path(c["out"])
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or (root / path).is_symlink()
            or sha(root / path) != digest
        ):
            raise ValueError("CV payload changed")
    report = json.loads((root / "report.json").read_text())
    if report["protocol_sha256"] != sha(config):
        raise ValueError("CV protocol changed")
    fold_lock = json.loads((root / "fold_lock.json").read_text())
    if report["fold_lock_sha256"] != sha(root / "fold_lock.json"):
        raise ValueError("fold lock changed")
    data = Path(c["data"])
    original = json.loads((data / "split_lock.json").read_text())
    a = np.load(data / "train_assays.npy")
    y = np.load(data / "train_targets.npy").astype(float)
    x = np.load(data / "train_features.npy", mmap_mode="r")
    rows = json.loads((data / "train_rows.json").read_text())
    assignment = fold_lock["assignments"]
    admitted = {key for key, role in original["roles"].items() if role == "train"}
    if set(assignment) != admitted or set(a) != admitted:
        raise ValueError("only exact original TRAIN assays allowed")
    for component in original["components"]:
        selected = set(component) & admitted
        if selected and len({assignment[key] for key in selected}) != 1:
            raise ValueError("reference component crosses folds")
    folds = np.array([assignment[key] for key in a])
    torch.set_num_threads(2)
    replay_errors = {}
    fold_wins = 0
    with np.load(root / "oof_predictions.npz", allow_pickle=False) as archive:
        for name in archive.files:
            maes = []
            corrs = []
            for assay in sorted(set(a)):
                mask = a == assay
                mae = float(np.abs(y[mask] - archive[name][mask]).mean())
                corr = float(np.corrcoef(rankdata(y[mask]), rankdata(archive[name][mask]))[0, 1])
                expected = report["aggregate"][name]["per_assay"][str(assay)]
                if abs(mae - expected["mae"]) > 1e-10 or abs(corr - expected["spearman"]) > 1e-10:
                    raise ValueError("independent per-protein metric mismatch")
                maes.append(mae)
                corrs.append(corr)
            expected = report["aggregate"][name]
            if (
                abs(float(np.mean(maes)) - expected["macro_mae"]) > 1e-10
                or abs(float(np.mean(corrs)) - expected["macro_spearman"]) > 1e-10
            ):
                raise ValueError("macro metric mismatch")
        for heldout in range(c["folds"]):
            directory = root / f"fold{heldout}"
            fold_report = json.loads((directory / "report.json").read_text())
            train = folds != heldout
            valid = ~train
            if set(fold_report["train_assays"]) != set(a[train]) or set(
                fold_report["heldout_assays"]
            ) != set(a[valid]):
                raise ValueError("fold train/evaluation membership differs")
            if set(fold_report["train_assays"]) & set(fold_report["heldout_assays"]):
                raise ValueError("protein leakage across fold roles")
            # Recalculate fold MAE independently from OOF arrays for the majority gate.
            fold_mae = {}
            for name in ["ridge", "router"]:
                fold_mae[name] = float(
                    np.mean(
                        [
                            np.abs(y[a == key] - archive[name][a == key]).mean()
                            for key in set(a[valid])
                        ]
                    )
                )
                if abs(fold_mae[name] - fold_report["reports"][name]["macro_mae"]) > 1e-10:
                    raise ValueError("fold macro MAE differs")
            fold_wins += fold_mae["router"] < fold_mae["ridge"]
            with np.load(directory / "ridge.npz", allow_pickle=False) as arrays:
                pred = numeric_predict(arrays, x[valid], "linear", False).astype(np.float32)
            error = float(np.max(np.abs(pred - archive["ridge"][valid])))
            if error > 1e-5:
                raise ValueError("fold-specific Ridge replay differs")
            replay_errors[f"fold{heldout}_ridge"] = error
            heldout_ids = np.flatnonzero(valid)
            ids = heldout_ids[np.linspace(0, len(heldout_ids) - 1, 48, dtype=int)]
            sites = []
            masks = []
            for i in ids:
                row = rows[i]
                ref = original["assays"][row["assay"]]["target_seq"]
                seq, _ = reconstruct(ref, row["mutant"])
                site, mask = site_features(ref, seq)
                sites.append(site)
                masks.append(mask)
            sites = torch.from_numpy(np.stack(sites))
            masks = torch.from_numpy(np.stack(masks))
            restored = []
            for seed in c["seeds"]:
                model = additive_network().eval()
                model.load_state_dict(
                    torch.load(
                        directory / f"additive_seed{seed}.pt", map_location="cpu", weights_only=True
                    )
                )
                with torch.inference_mode():
                    pred = model(sites, masks).numpy() * fold_report["scale"]
                error = float(np.max(np.abs(pred - archive[f"additive_seed{seed}"][ids])))
                if error > 1e-5:
                    raise ValueError("fold-specific neural checkpoint replay differs")
                replay_errors[f"fold{heldout}_seed{seed}"] = error
                restored.append(pred.astype(float))
            error = float(np.max(np.abs(np.mean(restored, axis=0) - archive["additive_mean"][ids])))
            if error > 1e-5:
                raise ValueError("fold ensemble replay differs")
        n = np.array([r["mutation_count"] for r in rows])
        expected = np.where(n == 1, archive["additive_mean"], archive["ridge"])
        np.testing.assert_array_equal(expected, archive["router"])
    candidate = report["aggregate"]["router"]
    baseline = report["aggregate"]["ridge"]
    passed = (
        candidate["macro_mae"] < baseline["macro_mae"]
        and candidate["macro_spearman"] >= baseline["macro_spearman"] - 0.01
        and fold_wins >= 3
    )
    if (
        bool(passed) != report["gate"]["passed"]
        or int(fold_wins) != report["gate"]["folds_better_mae"]
    ):
        raise ValueError("independent CV gate differs")
    write(
        root.parent / "verification.json",
        dict(
            status="PASS",
            proteins=len(admitted),
            rows=len(y),
            folds=5,
            methods=6,
            fold_specific_models_checked=20,
            neural_replay_records_per_fold=48,
            max_abs_errors=replay_errors,
            gate_verified=True,
            original_validation_arrays_read=False,
            test_assessed=False,
            checker_sha256=sha(__file__),
            run_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(json.dumps(dict(gate=report["gate"], max_replay_error=max(replay_errors.values()))))


if __name__ == "__main__":
    run()
