"""Independent TRAIN-CV selection, selected-weight and fixed validation replay."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import feature
from minimol.fluoro_projection import physical
from minimol.lab_runtime import numeric_predict
from minimol.megascale_cv import residual_network
from minimol.stability_candidates import site_features


def hierarchy(y, p, refs, mapping):
    groups = {}
    reference_errors = []
    for ref in sorted(set(refs)):
        mask = refs == ref
        mae = float(np.abs(y[mask] - p[mask]).mean())
        rho = float(np.corrcoef(rankdata(y[mask]), rankdata(p[mask]))[0, 1])
        groups.setdefault(mapping[ref], []).append((mae, rho))
        reference_errors.append(mae)
    return dict(
        component_macro_mae=float(
            np.mean([np.mean([v[0] for v in group]) for group in groups.values()])
        ),
        component_macro_spearman=float(
            np.mean([np.mean([v[1] for v in group]) for group in groups.values()])
        ),
        reference_mae=float(np.mean(reference_errors)),
    )


def compare(actual, expected):
    for key in ["component_macro_mae", "component_macro_spearman"]:
        if abs(actual[key] - expected[key]) > 1e-10:
            raise ValueError("independent hierarchical metric differs")
    if abs(actual["reference_mae"] - expected["reference"]["macro_mae"]) > 1e-10:
        raise ValueError("reference aggregation differs")


def sample_features(rows, ids, lock):
    dense = []
    site = []
    masks = []
    for i in ids:
        row = rows[i]
        reference = lock["references"][row["reference_id"]]["reference"]
        dense.append(feature(reference, row["variant"]))
        s, m = site_features(reference, row["variant"])
        site.append(s)
        masks.append(m)
    return (
        physical(np.stack(dense)),
        torch.from_numpy(np.stack(site)),
        torch.from_numpy(np.stack(masks)),
    )


def run():
    config = Path("configs/research/megascale_cv_v1.json")
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen CV recipe/input changed")
    root = Path(c["out"])
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or (root / p).is_symlink() or sha(root / p) != digest:
            raise ValueError("frozen CV payload changed")
    report = json.loads((root / "report.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    if report["protocol_sha256"] != sha(config) or report["selection_sha256"] != sha(
        root / "selection.json"
    ):
        raise ValueError("executed CV/selection changed")
    model_lock = json.loads((root / "final/model_lock.json").read_text())
    if (
        model_lock["selection_sha256"] != sha(root / "selection.json")
        or model_lock["method"] != selection["method"]
    ):
        raise ValueError("final weights not linked to TRAIN-only selection")
    for name, digest in model_lock["files"].items():
        if sha(root / "final" / name) != digest:
            raise ValueError("selected final weight changed")
    lock = json.loads(Path(c["split_lock"]).read_text())
    assignment = json.loads((root / "fold_lock.json").read_text())["assignments"]
    mapping = {
        ref: f"component{i}" for i, group in enumerate(lock["fresh_components"]) for ref in group
    }
    train_rows = pq.read_table(c["train"]).to_pylist()
    y = np.array([r["ddg_score"] for r in train_rows])
    refs = np.array([r["reference_id"] for r in train_rows])
    admitted = {key for key, role in lock["roles"].items() if role == "train"}
    if set(assignment) != admitted or set(refs) != admitted:
        raise ValueError("exact original TRAIN required")
    for group in lock["fresh_components"]:
        selected = set(group) & admitted
        if selected and len({assignment[key] for key in selected}) != 1:
            raise ValueError("component crosses fold roles")
    fold_index = np.array([assignment[key] for key in refs])
    torch.set_num_threads(2)
    errors = {}
    fold_scores = []
    with np.load(root / "oof_predictions.npz", allow_pickle=False) as archive:
        actual = {name: hierarchy(y, archive[name], refs, mapping) for name in archive.files}
        for name, value in actual.items():
            compare(value, selection["reports"][name])
            compare(value, report["cv_reports"][name])
        for fold in range(5):
            directory = root / f"fold{fold}"
            saved = json.loads((directory / "report.json").read_text())
            valid = fold_index == fold
            if set(saved["heldout_references"]) != set(refs[valid]) or set(
                saved["train_references"]
            ) != set(refs[~valid]):
                raise ValueError("checkpoint fit/eval role differs")
            scores = {
                name: hierarchy(y[valid], archive[name][valid], refs[valid], mapping)
                for name in archive.files
            }
            for name, value in scores.items():
                compare(value, saved["reports"][name])
            fold_scores.append(scores)
            ids = np.flatnonzero(valid)
            ids = ids[np.linspace(0, len(ids) - 1, 32, dtype=int)]
            dense, site, masks = sample_features(train_rows, ids, lock)
            for alpha in c["alphas"]:
                with np.load(directory / f"ridge{alpha}.npz", allow_pickle=False) as arrays:
                    p = numeric_predict(arrays, dense, "linear", False)
                error = float(np.max(np.abs(p - archive[f"ridge{alpha}"][ids])))
                if error > 1e-5:
                    raise ValueError("fold Ridge replay differs")
                errors[f"fold{fold}_ridge{alpha}"] = error
            restored = []
            with np.load(directory / "residual_predictions.npz", allow_pickle=False) as cached:
                local_ids = np.searchsorted(np.flatnonzero(valid), ids)
                for seed in c["seeds"]:
                    net = residual_network().eval()
                    net.load_state_dict(
                        torch.load(
                            directory / f"residual_seed{seed}.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                    )
                    with torch.inference_mode():
                        p = net(site, masks).numpy() * saved["scale"]
                    error = float(np.max(np.abs(p - cached[f"seed{seed}"][local_ids])))
                    if error > 1e-5:
                        raise ValueError("fold residual checkpoint replay differs")
                    errors[f"fold{fold}_seed{seed}"] = error
                    restored.append(p)
                # All heldout rows' fixed combinations, not just sampled checkpoints.
                for strength in c["strengths"]:
                    expected = archive["ridge10"][valid] + strength * cached["mean"]
                    np.testing.assert_array_equal(expected, archive[f"residual{strength}"][valid])
        eligible = []
        for name, value in actual.items():
            baseline = actual["ridge10"]
            wins = sum(
                s[name]["component_macro_mae"] < s["ridge10"]["component_macro_mae"]
                for s in fold_scores
            )
            if (
                name != "ridge10"
                and value["component_macro_mae"] < baseline["component_macro_mae"]
                and value["component_macro_spearman"] >= baseline["component_macro_spearman"] - 0.01
                and value["reference_mae"] <= baseline["reference_mae"] * 1.01
                and wins >= 3
            ):
                eligible.append(name)
        selected = (
            min(eligible, key=lambda k: (actual[k]["component_macro_mae"], k))
            if eligible
            else "ridge10"
        )
    if selected != selection["method"] or selected != report["selected_method"]:
        raise ValueError("independent TRAIN-only choice differs")
    rows = pq.read_table(c["validation"]).to_pylist()
    vy = np.array([r["ddg_score"] for r in rows])
    vrefs = np.array([r["reference_id"] for r in rows])
    with np.load(root / "validation_predictions.npz", allow_pickle=False) as archive:
        scores = {name: hierarchy(vy, archive[name], vrefs, mapping) for name in archive.files}
        for name, value in scores.items():
            compare(value, report["validation_reports"][name])
        ids = np.linspace(0, len(rows) - 1, 64, dtype=int)
        dense, site, masks = sample_features(rows, ids, lock)
        with np.load(root / "final/ridge.npz", allow_pickle=False) as arrays:
            prediction = numeric_predict(arrays, dense, "linear", False)
        if selected.startswith("residual"):
            residual = []
            for seed in c["seeds"]:
                net = residual_network().eval()
                net.load_state_dict(
                    torch.load(
                        root / "final" / f"residual_seed{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                with torch.inference_mode():
                    residual.append(net(site, masks).numpy() * model_lock["scale"])
            prediction += float(selected[len("residual") :]) * np.mean(residual, axis=0)
        error = float(np.max(np.abs(prediction - archive["selected"][ids])))
        if error > 1e-5:
            raise ValueError("selected final checkpoint replay differs")
        errors["selected_final"] = error
        with np.load(
            Path(c["controls"]) / "validation_predictions.npz", allow_pickle=False
        ) as cached:
            for name in ["ridge", "extra_trees"]:
                np.testing.assert_array_equal(cached[name], archive[name])
        baseline = min(
            ["ridge", "extra_trees"], key=lambda name: scores[name]["component_macro_mae"]
        )
        control = scores[baseline]
        score = scores["selected"]
        advance = (
            selected != "ridge10"
            and score["component_macro_mae"] < control["component_macro_mae"]
            and score["component_macro_spearman"] >= control["component_macro_spearman"] - 0.01
            and score["reference_mae"] <= control["reference_mae"] * 1.01
        )
        if bool(advance) != report["validation_advance"]:
            raise ValueError("validation gate differs")
    write(
        root.parent / "verification.json",
        dict(
            status="PASS",
            selected_method=selected,
            validation_advance=bool(advance),
            train_rows=len(y),
            train_references=len(admitted),
            folds=5,
            methods=len(actual),
            fold_specific_checkpoints_checked=30,
            sampled_records_per_fold=32,
            final_records=64,
            max_abs_errors=errors,
            test_assessed=False,
            new_raw_label_queries=0,
            checker_sha256=sha(__file__),
            run_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(
        json.dumps(
            dict(
                status="PASS",
                method=selected,
                validation_advance=bool(advance),
                max_error=max(errors.values()),
            )
        )
    )


if __name__ == "__main__":
    run()
