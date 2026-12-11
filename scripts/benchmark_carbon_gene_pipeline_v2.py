"""Resume completed Carbon output without rerunning it; preserve v1 failure and budget."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import benchmark_carbon_gene_pipeline_v1 as base
from benchmark_carbon_cds_v1 import sha, write

REPO = Path(__file__).resolve().parents[1]


def prepare(out, previous):
    os.chdir(REPO)
    previous = Path(previous).resolve()
    prior = json.loads((previous / "protocol.json").read_text())
    job = json.loads((previous / "carbon_pipeline.execution.json").read_text())
    failure = json.loads((previous / "failure.json").read_text())
    if job["exit_code"] != 0:
        raise ValueError("completed original Carbon job required")
    root = Path(out).resolve()
    base.prepare(root)
    p = json.loads((root / "protocol.json").read_text())
    if p["files"] != prior["files"] or p["model_weights_sha256"] != prior["model_weights_sha256"]:
        raise ValueError("reuse requires exact source/pipeline/weight identity")
    shutil.copytree(previous / "carbon", root / "carbon")
    p.update(
        resume_runner_sha256=sha(__file__),
        decoder="unchanged author Numba Viterbi reference plus transition/confidence networks",
        inherited_wall_seconds=failure["seconds"],
        previous_stage=str(previous),
        reused_carbon_files={
            str(f.relative_to(root)): sha(f) for f in (root / "carbon").rglob("*") if f.is_file()
        },
        previous_carbon_execution_sha256=sha(previous / "carbon_pipeline.execution.json"),
        previous_protocol_sha256=sha(previous / "protocol.json"),
        fix="relative code-path lookup avoided by invoking native tiling from repository cwd; v1 code/receipts unchanged",
    )
    (root / "protocol.json").write_text(json.dumps(p, indent=2) + "\n")


def run(root):
    os.chdir(REPO)
    root, p = base.check(root)
    if p["resume_runner_sha256"] != sha(__file__):
        raise ValueError("resume code changed")
    for name, digest in p["reused_carbon_files"].items():
        if sha(root / name) != digest:
            raise ValueError("reused Carbon outputs changed")
    write(
        root / "started.json",
        dict(started_unix=time.time(), inherited_wall_seconds=p["inherited_wall_seconds"]),
    )
    start = time.monotonic()
    jobs = []
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO / "src"),
        NUMBA_CACHE_DIR=str(root / "numba_cache"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )

    def invoke(name, args):
        remaining = 600 - p["inherited_wall_seconds"] - (time.monotonic() - start)
        if remaining <= 0:
            raise TimeoutError("original series600second budget exhausted")
        tick = time.monotonic()
        with (
            (root / f"{name}.stdout.log").open("x") as out,
            (root / f"{name}.stderr.log").open("x") as err,
        ):
            r = subprocess.run(
                args, cwd=root, env=env, stdout=out, stderr=err, timeout=min(180, remaining)
            )
        j = dict(name=name, args=args, exit_code=r.returncode, seconds=time.monotonic() - tick)
        jobs.append(j)
        write(root / f"{name}.execution.json", j)
        if r.returncode:
            raise RuntimeError(name + " failed; preserve logs")

    try:
        tick = time.monotonic()
        base.tracks(root)
        jobs.append(
            dict(name="compact_tracks", exit_code=0, seconds=time.monotonic() - tick, cwd=str(REPO))
        )
        pipeline = root / "vendor"
        invoke(
            "compact_decode",
            [
                sys.executable,
                str(pipeline / "src/post_processing.py"),
                "--input",
                str(root / "hybrid/tracks.raw_probs.parquet"),
                "--output",
                str(root / "hybrid/prediction"),
                "--viterbi_backend",
                "numba",
                "--codon_table",
                str(pipeline / "codon_tables/standard.json"),
                "--device",
                "cuda",
            ],
        )
        for name in ["carbon", "hybrid"]:
            if (root / (name + "_WARNING")).exists():
                raise ValueError("codon table warning retained")
            for threshold in [0.1, 0.0]:
                invoke(
                    f"{name}_eval_{threshold}",
                    [
                        sys.executable,
                        str(pipeline / "src/evaluation.py"),
                        "--pred",
                        str(root / name / "prediction"),
                        "--genome_dir",
                        str(root / "reference"),
                        "--codon-table",
                        str(pipeline / "codon_tables/standard.json"),
                        "--confidence-threshold",
                        str(threshold),
                        "--output-json",
                        str(root / name / f"metrics_{threshold}.json"),
                    ],
                )
        write(
            root / "report.json",
            dict(
                status="COMPLETE_CHROMOSOME_GENE_COMPARISON_WITH_REUSED_CARBON",
                jobs=jobs,
                inherited_wall_seconds=p["inherited_wall_seconds"],
                total_series_seconds=p["inherited_wall_seconds"] + time.monotonic() - start,
                protocol_sha256=sha(root / "protocol.json"),
                new_training=False,
                carbon_rerun=False,
                scope=p["scope"],
            ),
        )
    except Exception as e:
        write(
            root / "failure.json",
            dict(
                error_type=type(e).__name__,
                error=str(e),
                jobs=jobs,
                seconds=time.monotonic() - start,
            ),
        )
        raise


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["prepare", "run"])
    a.add_argument("--root", required=True)
    a.add_argument("--previous")
    v = a.parse_args()
    if v.action == "prepare":
        prepare(v.root, v.previous)
    else:
        run(v.root)
