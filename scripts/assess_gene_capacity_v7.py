"""Verify three matched data/capacity arms and independently replay all cached metrics."""

import json
from pathlib import Path

import numpy as np
from assess_gene_context_v3 import checked_metrics

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_objectives import proper_score_key

ROOT = Path("artifacts/gene_basidio_v7")
ARMS = ["compact_control", "compact_basidio", "expanded_basidio"]


def run():
    reports, configs = {}, {}
    for arm in ARMS:
        cfg = Path(f"configs/research/gene_capacity_{arm}_v7.json")
        p = json.loads(cfg.read_text())
        folder = ROOT / arm
        r = json.loads((folder / "report.json").read_text())
        assert r["config_sha256"] == sha(cfg)
        for mode, field in [("best", "best_sha256"), ("last", "last_sha256")]:
            assert r[field] == sha(folder / f"{mode}.pt")
        for path, digest in p["code_sha256"].items():
            assert sha(path) == digest, path
        assert (
            proper_score_key(r["selected"], r["initial"], p["f1_tolerance"], p["brier_tolerance"])
            is not None
        )
        data_report = Path(p["train_data"]) / "report.json"
        assert sha(data_report) == p["data_report_sha256"]["train"]
        for genus, path in p["cohorts"].items():
            data = Path(path)
            assert sha(data / "report.json") == p["data_report_sha256"][genus]
            c, y = [
                np.load(data / f"validation_{name}.npy", mmap_mode="r")
                for name in ["codes", "labels"]
            ]
            offsets = json.loads((data / "validation_offsets.json").read_text())
            caches = [
                (f"best_{genus}.npz", "probabilities", r["selected"][genus]),
                (f"last_{genus}.npz", "probabilities", r["last"][genus]),
                (f"selected32_{genus}.npz", "native", r["secondary"][genus]["native32"]),
                (f"selected32_{genus}.npz", "rc_average", r["secondary"][genus]["rc_average32"]),
            ]
            for filename, key, expected in caches:
                with np.load(folder / filename) as cache:
                    score = checked_metrics(cache[key], y, c, offsets)
                for metric in ["macro_f1", "macro_brier"]:
                    assert abs(score[metric] - expected[metric]) < 1e-12
        manifest = json.loads((folder / "bundle/manifest.json").read_text())
        assert (
            manifest["tensor_export_exact"] and manifest["standalone_cpu_replay_max_abs_error"] == 0
        )
        for name, digest in manifest["files"].items():
            assert sha(folder / "bundle" / name) == digest
        reports[arm], configs[arm] = r, p
    varying = {"arm", "model_variant", "train_data", "data_report_sha256"}
    shared = [{k: v for k, v in p.items() if k not in varying} for p in configs.values()]
    assert shared[0] == shared[1] == shared[2]
    assert configs[ARMS[1]]["train_data"] == configs[ARMS[2]]["train_data"]
    assert configs[ARMS[0]]["model_variant"] == configs[ARMS[1]]["model_variant"] == "compact"
    assert {r["steps_completed"] for r in reports.values()} == {300}
    for name in ["codes", "labels"]:
        old = np.load(Path(configs[ARMS[0]]["train_data"]) / f"train_{name}.npy", mmap_mode="r")
        new = np.load(Path(configs[ARMS[1]]["train_data"]) / f"train_{name}.npy", mmap_mode="r")
        assert np.array_equal(old, new[: len(old)]), "original TRAIN prefix changed"
    proof_path = ROOT / "initial_predictions/report.json"
    proof = json.loads(proof_path.read_text())
    assert sha(proof_path) == configs[ARMS[0]]["initialization_proof_sha256"]
    assert all(v["compact_expanded_max_abs_error"] == 0 for v in proof["errors"].values())
    for name, digest in proof["files"].items():
        assert sha(proof_path.parent / name) == digest
    for p in configs.values():
        assert sha(p["parent"]) == p["parent_sha256"] == proof["parent_sha256"]
        assert sha(ROOT / "capacity_profile.json") == p["profile_sha256"]
        assert sha(ROOT / "acquisition_plan.json") == p["source_plan_sha256"]
    data = json.loads((ROOT / "data2/report.json").read_text())
    for name, digest in data["files"].items():
        assert sha(ROOT / "data2" / name) == digest
    signed = json.loads((ROOT / "selected_signed_codes_audit.json").read_text())
    assert signed["mismatched_positions"] == 0 and signed["checked_occurrences"] == 786
    effects = {}
    for label, a, b in [("added_data", ARMS[0], ARMS[1]), ("extra_ffn", ARMS[1], ARMS[2])]:
        effects[label] = dict(
            mean_brier_relative_gain=1
            - reports[b]["selected_macro_genus_brier"] / reports[a]["selected_macro_genus_brier"],
            mean_f1_delta=reports[b]["selected_macro_genus_f1"]
            - reports[a]["selected_macro_genus_f1"],
            native16_by_genus={
                g: {
                    m: reports[b]["selected"][g][m] - reports[a]["selected"][g][m]
                    for m in ["macro_f1", "macro_brier"]
                }
                for g in configs[a]["cohorts"]
            },
        )
    write(
        ROOT / "assessment.json",
        dict(
            status="PASS_MATCHED_THREE_ARM_METRIC_DATA_AND_EXPORT_AUDIT",
            matched_updates=300,
            identical_initial_function=True,
            proper_score_winner=min(
                reports, key=lambda a: reports[a]["selected_macro_genus_brier"]
            ),
            effects=effects,
            reports={
                a: dict(
                    parameters=r["parameters"],
                    selected=r["selected"],
                    secondary=r["secondary"],
                    best_step=r["best_step"],
                    seconds=r["seconds"],
                    mean_f1=r["selected_macro_genus_f1"],
                    mean_brier=r["selected_macro_genus_brier"],
                )
                for a, r in reports.items()
            },
            reserved_labels_read=False,
            independent_test=False,
            carbon_a_beaten=False,
            equal_epochs=False,
            equal_flops=False,
            convergence_proven=False,
            old_train_prefix_exact=True,
            train_file_hashes_checked=True,
            independent_cached_metric_replay=True,
            runner_sha256=sha(__file__),
            report_sha256={a: sha(ROOT / a / "report.json") for a in ARMS},
        ),
    )


if __name__ == "__main__":
    run()
