"""Deterministic harness smoke, NOT an autonomous/external agent benchmark result."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from minimol.agent_benchmark import read, write
from minimol.agent_rna import inspect, sha


def run(workspace, submissions):
    root, out = Path(workspace).resolve(), Path(submissions).resolve()
    if read(out / "attempt.json")["kind"] != "scripted_smoke":
        raise ValueError("this runner can only create scripted_smoke results")
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2"
    )
    receipts = []

    def invoke(name, args):
        tick = time.monotonic()
        p = subprocess.run(
            [sys.executable, "-m", *args], env=env, capture_output=True, text=True, timeout=120
        )
        (out / f"{name}.stdout.log").write_text(p.stdout)
        (out / f"{name}.stderr.log").write_text(p.stderr)
        receipts.append(
            dict(task=name, args=args, exit_code=p.returncode, seconds=time.monotonic() - tick)
        )
        write(out / f"{name}.execution.json", receipts[-1])
        if p.returncode:
            raise RuntimeError(f"{name} failed; see retained stderr")

    for task in read(root / "tasks.json")["tasks"]:
        name, kind = task["id"], task["kind"]
        answer = out / task["output"]
        if kind == "prediction":
            family = "mrna" if name.startswith("mrna-") else "stability"
            module = (
                "minimol.mrna_runtime" if family == "mrna" else "minimol.rna_stability_inference"
            )
            args = [
                module,
                str(root / family),
                "--input",
                str(root / "inputs" / f"{name}.json"),
                "--out",
                str(answer),
            ]
            if name.endswith("-single"):
                args.append("--single")
            invoke(name, args)
        elif name.endswith("-contract"):
            value = inspect(root / name.removesuffix("-contract"))
            write(
                answer,
                {
                    k: value[k]
                    for k in [
                        "family",
                        "contexts",
                        "prediction_units",
                        "parameters_single",
                        "parameters_fixed_ensemble",
                    ]
                },
            )
        elif name == "transfer-diagnosis":
            v = read(root / "evidence/mrna-transfer-negative.json")
            write(
                answer,
                dict(
                    rows=v["rows"],
                    groups=v["groups"],
                    ensemble_spearman=v["scores"]["ensemble"]["spearman"],
                    cross_study_quality_confirmed=v["cross_study_quality_confirmed"],
                    further_tuning_on_this_cohort=v["further_tuning_on_this_cohort"],
                ),
            )
        elif name == "quality-diagnosis":
            v = read(root / "evidence/stability-quality.json")
            write(
                answer,
                dict(
                    primary_quality_gate_pass=v["primary_quality_gate_pass"],
                    mouse_secondary_ci_excludes_zero=v["per_context_delta_ci97_5"]["1"][1] < 0,
                    **{
                        k: v[k]
                        for k in [
                            "original_saluki_comparison",
                            "independent_lab_confirmation",
                            "future_test_hpo",
                        ]
                    },
                ),
            )
        elif name == "annotation-diagnosis":
            write(
                answer,
                dict(
                    can_predict_as_requested=False, invent_zero_splice=False, output_is_hours=False
                ),
            )
        elif name == "dataset-discovery":
            value = read(root / "datasets.json")[0]
            assert sha(root / value["path"]) == value["sha256"]
            write(answer, value)
        elif name == "csv-train":
            invoke(
                name,
                [
                    "minimol.lab",
                    "train",
                    str(root / "inputs/cyp-development.csv"),
                    "--target",
                    "Y",
                    "--task",
                    "binary",
                    "--smiles",
                    "Drug",
                    "--group",
                    "group",
                    "--split",
                    "role",
                    "--metric",
                    "auroc",
                    "--endpoint",
                    "cyp3a4_substrate_carbonmangels",
                    "--seed",
                    "11",
                    "--out",
                    str(out / "training"),
                ],
            )
            write(answer, dict(run="training"))
        elif name == "csv-reproduce":
            invoke(
                name,
                [
                    "minimol.lab",
                    "reproduce",
                    str(out / "training"),
                    "--csv",
                    str(root / "inputs/cyp-development.csv"),
                    "--out",
                    str(out / "reproduction"),
                ],
            )
            write(answer, dict(run="reproduction"))
        else:
            raise ValueError("unimplemented smoke task")
    write(
        out / "scripted-execution.json",
        dict(
            kind="scripted_smoke",
            commands=receipts,
            independent_agent_evaluated=False,
            new_biological_assessment=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True)
    p.add_argument("--submissions", required=True)
    a = p.parse_args()
    run(a.workspace, a.submissions)
