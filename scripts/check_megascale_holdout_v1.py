"""Independent frozen newTEST metrics, cohort QC and model replay from cached targets."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import feature
from minimol.fluoro_projection import physical
from minimol.lab_runtime import numeric_predict
from minimol.megascale_candidate import predict
from minimol.megascale_holdout import checked_config, prediction_proof
from minimol.stability_candidates import additive_network, site_features


def run():
    c = checked_config()
    root = Path(c["out"])
    prediction_proof(root)
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError("frozen assessment payload changed")
    assessment = json.loads((root / "assessment.json").read_text())
    if assessment["protocol_sha256"] != sha("configs/research/megascale_holdout_v1.json"):
        raise ValueError("TEST protocol changed")
    inputs = json.loads((root / "input_lock.json").read_text())
    rows = inputs["rows"]
    lock = json.loads(Path(c["split_lock"]).read_text())
    refs = np.array([r["reference_id"] for r in rows])
    mapping = {
        key: f"component{i}" for i, group in enumerate(lock["fresh_components"]) for key in group
    }
    admitted = {key for key, role in lock["roles"].items() if role == "test"}
    if set(refs) != admitted or len(rows) != c["expected_rows"] or len(admitted) != 14:
        raise ValueError("exact newTEST cohort differs")
    y = np.load(root / "targets.npy")
    finite = np.load(root / "finite_mask.npy")
    np.testing.assert_array_equal(finite, np.isfinite(y))
    selected_refs = set(refs[finite])
    groups = {mapping[k] for k in selected_refs}
    qc = bool(
        finite.mean() >= c["minimum_finite_coverage"]
        and selected_refs == admitted
        and len(groups) == 8
        and all(
            ((refs == key) & finite).sum() >= c["minimum_rows_per_reference"]
            for key in selected_refs
        )
    )
    if qc != assessment["qc_passed"] or int(finite.sum()) != assessment["scored_rows"]:
        raise ValueError("finite target QC differs")
    errors = {}
    gate = False
    if qc:
        with np.load(root / "predictions.npz", allow_pickle=False) as archive:
            for name in c["methods"]:
                per_group = {}
                reference_errors = []
                for key in sorted(selected_refs):
                    keep = (refs == key) & finite
                    p = archive[name][keep]
                    target = y[keep]
                    mae = float(np.abs(p - target).mean())
                    rho = (
                        float(np.corrcoef(rankdata(p), rankdata(target))[0, 1])
                        if np.ptp(p) > 0 and np.ptp(target) > 0
                        else None
                    )
                    expected = assessment["reports"][name]["reference"]["per_assay"][key]
                    if abs(mae - expected["mae"]) > 1e-10 or (rho is None) != (
                        expected["spearman"] is None
                    ):
                        raise ValueError("independent reference metric mismatch")
                    if rho is not None and abs(rho - expected["spearman"]) > 1e-10:
                        raise ValueError("independent reference rank mismatch")
                    per_group.setdefault(mapping[key], []).append((mae, rho))
                    reference_errors.append(mae)
                maes = []
                correlations = []
                for key, values in per_group.items():
                    mae = float(np.mean([v[0] for v in values]))
                    cor = [v[1] for v in values if v[1] is not None]
                    rho = float(np.mean(cor)) if cor else None
                    expected = assessment["reports"][name]["per_component"][key]
                    if abs(mae - expected["mae"]) > 1e-10 or (rho is None) != (
                        expected["spearman"] is None
                    ):
                        raise ValueError("independent component metric mismatch")
                    if rho is not None and abs(rho - expected["spearman"]) > 1e-10:
                        raise ValueError("independent component rank mismatch")
                    maes.append(mae)
                    if rho is not None:
                        correlations.append(rho)
                expected = assessment["reports"][name]
                if (
                    abs(float(np.mean(maes)) - expected["component_macro_mae"]) > 1e-10
                    or abs(float(np.mean(reference_errors)) - expected["reference"]["macro_mae"])
                    > 1e-10
                ):
                    raise ValueError("independent hierarchical MAE mismatch")
                if (
                    correlations
                    and abs(float(np.mean(correlations)) - expected["component_macro_spearman"])
                    > 1e-10
                ):
                    raise ValueError("independent hierarchical rank mismatch")
            reports = assessment["reports"]
            best = min(
                ["ridge", "extra_trees"],
                key=lambda name: (reports[name]["component_macro_mae"], name),
            )
            base = reports[best]
            candidate = reports["candidate"]
            gate = bool(
                candidate["component_macro_mae"] < base["component_macro_mae"]
                and candidate["component_macro_spearman"] >= base["component_macro_spearman"] - 0.01
                and candidate["reference"]["macro_mae"] <= base["reference"]["macro_mae"] * 1.01
            )
            if (
                gate != assessment["observed_primary_gate_passed"]
                or best != assessment["strongest_mae_control"]
            ):
                raise ValueError("observed strict primary gate differs")
            for name in ["ridge", "extra_trees", "additive_mean"]:
                delta = np.array(
                    [
                        candidate["per_component"][k]["mae"]
                        - reports[name]["per_component"][k]["mae"]
                        for k in sorted(groups)
                    ]
                )
                rng = np.random.default_rng(c["bootstrap_seed"])
                boot = delta[
                    rng.integers(len(delta), size=(c["bootstrap_draws"], len(delta)))
                ].mean(axis=1)
                expected = assessment["paired"][name]
                np.testing.assert_allclose(
                    np.quantile(boot, [0.025, 0.975]),
                    expected["descriptive_component_bootstrap_interval"],
                    rtol=0,
                    atol=1e-12,
                )
            records = []
            ids = []
            for key in sorted(admitted):
                selected = np.flatnonzero(refs == key)
                ids.extend(selected[np.linspace(0, len(selected) - 1, 6, dtype=int)].tolist())
            sites = []
            masks = []
            dense = []
            for i, row in enumerate(rows):
                reference = lock["references"][row["reference_id"]]["reference"]
                dense.append(feature(reference, row["variant"]))
            x = physical(np.stack(dense))
            for name in ["ridge", "extra_trees"]:
                with np.load(Path(c["controls"]) / f"{name}.npz", allow_pickle=False) as arrays:
                    values = numeric_predict(
                        arrays, x, "linear" if name == "ridge" else "extra_trees", False
                    )
                error = float(np.max(np.abs(values - archive[name])))
                if error > 1e-5:
                    raise ValueError("frozen control numeric replay mismatch")
                errors[name] = error
            for i in ids:
                row = rows[i]
                reference = lock["references"][row["reference_id"]]["reference"]
                records.append(dict(id=str(i), reference=reference, variant=row["variant"]))
                s, m = site_features(reference, row["variant"])
                sites.append(s)
                masks.append(m)
            result = predict(c["candidate"], records)
            error = float(
                np.max(
                    np.abs(
                        np.array([r["stability_score"] for r in result]) - archive["candidate"][ids]
                    )
                )
            )
            if error > 1e-5:
                raise ValueError("native candidate replay mismatch")
            errors["candidate"] = error
            torch.set_num_threads(2)
            site = torch.from_numpy(np.stack(sites))
            mask = torch.from_numpy(np.stack(masks))
            means = []
            previous = json.loads((Path(c["controls"]) / "report.json").read_text())
            for seed in [11, 29, 47]:
                net = additive_network().eval()
                net.load_state_dict(
                    torch.load(
                        Path(c["controls"]) / f"additive_seed{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                with torch.inference_mode():
                    means.append(net(site, mask).numpy() * previous["train_scale"])
            error = float(np.max(np.abs(np.mean(means, axis=0) - archive["additive_mean"][ids])))
            if error > 1e-5:
                raise ValueError("previous neural baseline replay mismatch")
            errors["additive_mean"] = error
    write(
        root.parent / "verification.json",
        dict(
            status="PASS",
            qc_passed=qc,
            observed_primary_gate_passed=gate,
            methods=len(c["methods"]),
            input_rows=len(rows),
            scored_rows=int(finite.sum()),
            references=len(selected_refs),
            components=len(groups),
            native_records=84 if qc else 0,
            max_abs_errors=errors,
            new_raw_label_queries=0,
            training_fits=0,
            new_test_now_consumed=True,
            checker_sha256=sha(__file__),
            assessment_sha256=sha(root / "assessment.json"),
            prediction_lock_sha256=sha(root / "prediction_lock.json"),
            run_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(
        json.dumps(
            dict(
                status="PASS", qc=qc, gate=gate, max_error=max(errors.values()) if errors else None
            )
        )
    )


if __name__ == "__main__":
    run()
