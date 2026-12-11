"""Bind existing fourteen public challenges to a fresh reference in the participant environment."""

import argparse
import json
import subprocess
from pathlib import Path

from minimol import agent_benchmark as benchmark
from minimol.stability_runtime import sha


def prepare(python, out):
    python, out = Path(python).absolute(), Path(out).absolute()
    out.mkdir(parents=True, exist_ok=False)
    csv = Path("artifacts/csv_lab_v2/inputs/cyp3a4_substrate_carbonmangels.csv").resolve()
    reference = out / "operator-reference"
    args = [
        str(python),
        "-I",
        "-m",
        "minimol.lab",
        "train",
        str(csv),
        "--task",
        "binary",
        "--target",
        "Y",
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
        str(reference),
    ]
    with (
        (out / "reference.stdout.log").open("x") as stdout,
        (out / "reference.stderr.log").open("x") as stderr,
    ):
        subprocess.run(args, cwd="/tmp", stdout=stdout, stderr=stderr, check=True, timeout=120)
    root = out / "challenge"
    result = benchmark.prepare("artifacts/release_candidate_v2/unpacked", csv, reference, root)
    # Freeze this extra public contract before start. Do not relax numeric reference checks.
    contract = json.loads((reference / "report.json").read_text())
    binding = dict(
        schema="minimol_agent_runtime_binding_v1",
        environment=contract["environment"],
        lab_source_sha256=contract["source_code_sha256"],
        training_reference_sha256=sha(reference / "report.json"),
        dependency_lock_sha256=sha("artifacts/own_clean_install_v1/lock/requirements-hashed.txt"),
        benchmark_source_sha256=sha(benchmark.__file__),
        note="Operator reference fitted before participant attempt using the same installed runtime/dependencies. Public development data only; no new TEST or HPO.",
    )
    benchmark.write(root / "workspace/runtime-environment.json", binding)
    keypath = root / "evaluator/key.json"
    key = benchmark.read(keypath)
    key["workspace_files"] = benchmark.inventory(root / "workspace")
    keypath.write_text(json.dumps(key, indent=2) + "\n")
    benchmark.verified(root / "workspace", root / "evaluator")
    benchmark.write(
        out / "preparation.json",
        dict(
            **result,
            runtime_binding=binding,
            reference_fits=1,
            participant_fits=0,
            preparer_sha256=sha(__file__),
            new_test_queries=0,
        ),
    )
    print(json.dumps(dict(status="READY", tasks=14, matched_environment=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    prepare(a.python, a.out)
