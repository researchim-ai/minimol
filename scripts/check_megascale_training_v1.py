"""Independent hierarchical metrics and checkpoint/control replay; no TEST inputs/targets."""

import argparse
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
from minimol.stability_candidates import additive_network, site_features


def run(config_path="configs/research/megascale_training_v2.json"):
    config = Path(config_path)
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen recipe/input changed")
    root = Path(c["out"])
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError("frozen training payload changed")
    report = json.loads((root / "report.json").read_text())
    if report["protocol_sha256"] != sha(config):
        raise ValueError("executed recipe changed")
    lock = json.loads(Path(c["split_lock"]).read_text())
    component = {
        key: f"component{i}" for i, group in enumerate(lock["fresh_components"]) for key in group
    }
    rows = pq.read_table(c["validation"]).to_pylist()
    y = np.array([r["ddg_score"] for r in rows])
    ids = np.array([r["reference_id"] for r in rows])
    count = np.array([r["mutation_count"] for r in rows])
    if not all(lock["roles"][key] == "validation" for key in ids):
        raise ValueError("only new validation allowed for replay")
    native_indices = []
    for key in sorted(set(ids)):
        for n in sorted(set(count[ids == key])):
            indices = np.flatnonzero((ids == key) & (count == n))
            native_indices.extend(
                indices[np.linspace(0, len(indices) - 1, min(3, len(indices)), dtype=int)].tolist()
            )
    site = []
    masks = []
    dense = []
    for row in rows:
        reference = lock["references"][row["reference_id"]]["reference"]
        dense.append(feature(reference, row["variant"]))
    x = physical(np.stack(dense))
    native_indices = np.array(native_indices)
    for i in native_indices:
        row = rows[i]
        reference = lock["references"][row["reference_id"]]["reference"]
        s, m = site_features(reference, row["variant"])
        site.append(s)
        masks.append(m)
    site = torch.from_numpy(np.stack(site))
    masks = torch.from_numpy(np.stack(masks))
    torch.set_num_threads(2)
    errors = {}
    with np.load(root / "validation_predictions.npz", allow_pickle=False) as archive:
        for name in archive.files:
            groups = {}
            reference_errors = []
            for key in sorted(set(ids)):
                selected = ids == key
                p = archive[name][selected]
                target = y[selected]
                mae = float(np.abs(p - target).mean())
                rho = (
                    float(np.corrcoef(rankdata(p), rankdata(target))[0, 1])
                    if np.ptp(p) > 0 and np.ptp(target) > 0
                    else None
                )
                expected = report["reports"][name]["reference"]["per_assay"][str(key)]
                if abs(mae - expected["mae"]) > 1e-10 or (rho is None) != (
                    expected["spearman"] is None
                ):
                    raise ValueError("independent reference metric mismatch")
                if rho is not None and abs(rho - expected["spearman"]) > 1e-10:
                    raise ValueError("independent rank metric mismatch")
                groups.setdefault(component[key], []).append((mae, rho))
                reference_errors.append(mae)
            group_mae = []
            group_rho = []
            for group, values in groups.items():
                mae = float(np.mean([v[0] for v in values]))
                finite = [v[1] for v in values if v[1] is not None]
                rho = float(np.mean(finite)) if finite else None
                expected = report["reports"][name]["per_component"][group]
                if abs(mae - expected["mae"]) > 1e-10 or (rho is None) != (
                    expected["spearman"] is None
                ):
                    raise ValueError("independent component metric mismatch")
                if rho is not None and abs(rho - expected["spearman"]) > 1e-10:
                    raise ValueError("independent component rank mismatch")
                group_mae.append(mae)
                if rho is not None:
                    group_rho.append(rho)
            expected = report["reports"][name]
            if (
                abs(float(np.mean(group_mae)) - expected["component_macro_mae"]) > 1e-10
                or abs(float(np.mean(reference_errors)) - expected["reference"]["macro_mae"])
                > 1e-10
            ):
                raise ValueError("hierarchical aggregation mismatch")
            if (
                group_rho
                and abs(float(np.mean(group_rho)) - expected["component_macro_spearman"]) > 1e-10
            ):
                raise ValueError("hierarchical rank aggregation mismatch")
        for method in ["ridge", "extra_trees"]:
            with np.load(root / f"{method}.npz", allow_pickle=False) as arrays:
                p = numeric_predict(
                    arrays, x, "linear" if method == "ridge" else "extra_trees", False
                )
            error = float(np.max(np.abs(p - archive[method])))
            if error > 1e-5:
                raise ValueError("portable numeric control mismatch")
            errors[method] = error
        restored = []
        for seed in c["seeds"]:
            net = additive_network().eval()
            net.load_state_dict(
                torch.load(root / f"additive_seed{seed}.pt", map_location="cpu", weights_only=True)
            )
            with torch.inference_mode():
                p = net(site, masks).numpy() * report["train_scale"]
            error = float(np.max(np.abs(p - archive[f"additive_seed{seed}"][native_indices])))
            if error > 1e-5:
                raise ValueError("CPU/GPU checkpoint replay mismatch")
            errors[f"seed{seed}"] = error
            restored.append(p)
        if (
            np.max(np.abs(np.mean(restored, axis=0) - archive["additive_mean"][native_indices]))
            > 1e-5
        ):
            raise ValueError("ensemble replay mismatch")
        np.testing.assert_array_equal(
            archive["router"], np.where(count == 1, archive["additive_mean"], archive["ridge"])
        )
    scores = report["reports"]
    baseline = min(
        ["ridge", "extra_trees"], key=lambda name: (scores[name]["component_macro_mae"], name)
    )
    control = scores[baseline]
    eligible = [
        name
        for name in ["additive_mean", "router"]
        if scores[name]["component_macro_mae"] < control["component_macro_mae"]
        and scores[name]["component_macro_spearman"] >= control["component_macro_spearman"] - 0.01
        and scores[name]["reference"]["macro_mae"] <= control["reference"]["macro_mae"] * 1.01
    ]
    selected = (
        min(eligible, key=lambda name: (scores[name]["component_macro_mae"], name))
        if eligible
        else None
    )
    if (
        selected != report["selection"]["selected"]
        or baseline != report["selection"]["strongest_mae_control"]
    ):
        raise ValueError("independent selection gate differs")
    write(
        root.parent / "verification.json",
        dict(
            status="PASS",
            methods=len(scores),
            validation_references=len(set(ids)),
            validation_components=len(set(component[k] for k in ids)),
            rows=len(y),
            neural_replay_records=len(native_indices),
            max_abs_errors=errors,
            selection_verified=True,
            test_targets_read=False,
            test_assessed=False,
            training_fits=0,
            checker_sha256=sha(__file__),
            run_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(json.dumps(dict(status="PASS", selection=report["selection"], errors=errors)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/research/megascale_training_v2.json")
    run(parser.parse_args().config)
