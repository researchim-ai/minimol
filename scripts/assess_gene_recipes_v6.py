"""Verify the matched pair, replay cached metrics and compare ranking/calibration."""

import json
from pathlib import Path

import numpy as np
from assess_gene_context_v3 import checked_metrics
from diagnose_gene_models_v6 import error_summary

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_objectives import proper_score_key


def run():
    root = Path("artifacts/gene_diagnosis_v6")
    reports, configs, errors = {}, {}, {}
    for arm in ["bce", "bce_dice"]:
        cfg = Path(f"configs/research/gene_recipe_{arm}_v6.json")
        p = json.loads(cfg.read_text())
        folder = root / arm
        r = json.loads((folder / "report.json").read_text())
        if (
            r["config_sha256"] != sha(cfg)
            or r["best_sha256"] != sha(folder / "best.pt")
            or r["last_sha256"] != sha(folder / "last.pt")
        ):
            raise ValueError("frozen run identity mismatch")
        for path, digest in p["code_sha256"].items():
            if sha(path) != digest:
                raise ValueError("executed code changed")
        if (
            proper_score_key(r["selected"], r["initial"], p["f1_tolerance"], p["brier_tolerance"])
            is None
        ):
            raise ValueError("selected checkpoint violates predeclared safeguards")
        for genus, path in p["cohorts"].items():
            data = Path(path)
            c, y = [
                np.load(data / f"validation_{name}.npy", mmap_mode="r")
                for name in ["codes", "labels"]
            ]
            offsets = json.loads((data / "validation_offsets.json").read_text())
            for mode in ["best", "last"]:
                values = np.load(folder / f"{mode}_{genus}.npz")["probabilities"]
                score = checked_metrics(values, y, c, offsets)
                expected = r["selected" if mode == "best" else "last"][genus]
                if any(abs(score[k] - expected[k]) > 1e-12 for k in ["macro_f1", "macro_brier"]):
                    raise ValueError("cached metric replay differs")
            values = np.load(folder / f"best_{genus}.npz")["probabilities"]
            errors[f"{arm}_{genus}_native16"] = error_summary(values, y, c, offsets)
            secondary = np.load(folder / f"selected32_{genus}.npz")
            for mode, key in [("native", "native32"), ("rc_average", "rc_average32")]:
                score = checked_metrics(secondary[mode], y, c, offsets)
                if any(
                    abs(score[k] - r["secondary"][genus][key][k]) > 1e-12
                    for k in ["macro_f1", "macro_brier"]
                ):
                    raise ValueError("secondary cached metric replay differs")
        bundle = folder / "bundle"
        m = json.loads((bundle / "manifest.json").read_text())
        for name, digest in m["files"].items():
            if sha(bundle / name) != digest:
                raise ValueError("bundle identity mismatch")
        if not m["tensor_export_exact"] or m["standalone_cpu_replay_max_abs_error"] != 0:
            raise ValueError("bundle replay proof failed")
        reports[arm], configs[arm] = r, p
    shared = [
        {k: v for k, v in p.items() if k not in {"arm", "dice_weight"}} for p in configs.values()
    ]
    if (
        shared[0] != shared[1]
        or reports["bce"]["steps_completed"] != reports["bce_dice"]["steps_completed"]
    ):
        raise ValueError("matched pair differs beyond objective or completed step count")
    before = reports["bce_dice"]["selected_macro_genus_brier"]
    after = reports["bce"]["selected_macro_genus_brier"]
    write(
        root / "assessment.json",
        dict(
            status="COMPLETE_MATCHED_OBJECTIVE_AUDIT_AND_CACHED_METRIC_REPLAY",
            proper_score_winner=min(
                reports, key=lambda a: reports[a]["selected_macro_genus_brier"]
            ),
            bce_brier_relative_gain_over_dice=1 - after / before,
            bce_f1_delta_over_dice=reports["bce"]["selected_macro_genus_f1"]
            - reports["bce_dice"]["selected_macro_genus_f1"],
            matched_updates=reports["bce"]["steps_completed"],
            errors=errors,
            independent_sklearn_metric_replay=True,
            independent_test=False,
            thresholds_adopted=False,
            reserved_assessment_opened=False,
            model_parameters_changed=False,
            run_report_sha256={a: sha(root / a / "report.json") for a in reports},
            runner_sha256=sha(__file__),
        ),
    )


if __name__ == "__main__":
    run()
