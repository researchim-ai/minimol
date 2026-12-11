"""Replay CSV lab inference/reproduction from a wheel with checkout and source-data reads blocked."""

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from minimol import lab, lab_runtime

BOOT = """import sys,pathlib,runpy
out=pathlib.Path(sys.argv[1]).resolve(); source=pathlib.Path(sys.argv[2]).resolve(); deps=pathlib.Path(sys.argv[3]).resolve()
sys.path.insert(0,str(next((deps/'lib').glob('python*/site-packages'))))
sys.path.insert(0,str(out/'site'))
def guard(event,args):
 if event=='open' and args and isinstance(args[0],(str,bytes)):
  path=pathlib.Path(args[0]).resolve()
  if path.is_relative_to(source) and not(path.is_relative_to(out) or path.is_relative_to(deps)):
   raise RuntimeError('original checkout/source data access blocked')
sys.addaudithook(guard)
sys.argv=['minimol-lab',*sys.argv[4:]]
runpy.run_module('minimol.lab',run_name='__main__')
"""


def check(wheel, runs, dependencies, out):
    root = Path(__file__).resolve().parents[1]
    out = Path(out).resolve()
    dependencies = Path(dependencies).resolve()
    out.mkdir(parents=True, exist_ok=False)
    installed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--target",
            str(out / "site"),
            str(Path(wheel).resolve()),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    (out / "install.log").write_text(installed.stdout)
    # Keep the original clean environment untouched. Copy this small pure-Python
    # dependency from the training environment so exact-version reproduction is real.
    distribution = importlib.metadata.distribution("threadpoolctl")
    copied_dependency = {}
    for name in distribution.files:
        relative = Path(str(name))
        if relative.name != "threadpoolctl.py" and not relative.parts[0].startswith(
            "threadpoolctl-"
        ):
            continue
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unexpected threadpoolctl distribution path")
        destination = out / "site" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(distribution.locate_file(name), destination)
        copied_dependency[str(relative)] = lab_runtime.sha(destination)
    env = os.environ.copy()
    for key in ["PYTHONPATH", "RDBASE"]:
        env.pop(key, None)

    def command(name, argv, expected=0):
        p = subprocess.run(
            [
                str(dependencies / "bin/python"),
                "-I",
                "-S",
                "-c",
                BOOT,
                str(out),
                str(root),
                str(dependencies),
                *argv,
            ],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        (out / (name + ".json")).write_text(p.stdout)
        (out / (name + ".stderr.log")).write_text(p.stderr)
        if p.returncode != expected:
            raise RuntimeError(f"installed {name} failed; see saved stderr")
        return json.loads(p.stdout)

    sources = []
    parity = {}
    for folder in sorted(Path(runs).iterdir()):
        if not (folder / "manifest.json").exists():
            continue
        original, report = lab.read_run(folder)
        copied = out / "portable/runs" / folder.name
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(original, copied)
        frame, _ = lab_runtime.read_csv(report["source_path"])
        spec = report["contract"]["input"]
        columns = spec["features"] if spec["mode"] == "numeric" else [spec["smiles"]]
        inputs = frame[columns].head(8)
        path = out / "portable" / (folder.name + ".csv")
        inputs.to_csv(path, index=False)
        result = command(
            folder.name,
            [
                "predict",
                str(copied),
                "--csv",
                str(path),
                "--out",
                str(out / (folder.name + "_prediction.json")),
            ],
        )
        ref = lab_runtime.predict(original / report["selected_model"], inputs)
        error = float(np.max(np.abs(np.asarray(result["predictions"]) - ref)))
        if error > 1e-10:
            raise ValueError("installed prediction mismatch")
        parity[folder.name] = error
        sources.append((copied, report))
    if len(sources) < 2:
        raise ValueError("at least two completed real-data runs required")
    journal = command("journal", ["runs", "--root", str(out / "portable/runs")])
    if len(journal) != len(sources) or any(
        r["status"] != "COMPLETED_DEVELOPMENT_COMPARISON" for r in journal
    ):
        raise ValueError("journal lost completed runs")
    command("different_tasks", ["compare", str(sources[0][0]), str(sources[1][0])], expected=1)
    copied, report = next((p, r) for p, r in sources if r["contract"]["task"] == "binary")
    csv_path = out / "portable/reproduction.csv"
    shutil.copyfile(report["source_path"], csv_path)
    reproduced = command(
        "reproduction",
        ["reproduce", str(copied), "--csv", str(csv_path), "--out", str(out / "reproduced")],
    )
    for kind in report["models"]:
        for metric, expected in report["models"][kind]["metrics"].items():
            if abs(reproduced["models"][kind]["metrics"][metric] - expected) > 1e-10:
                raise ValueError("reproduced development metrics mismatch")
    result = dict(
        status="PASS_ISOLATED_CSV_PREDICT_JOURNAL_COMPARE_AND_REPRODUCTION",
        prediction_max_errors=parity,
        original_checkout_source_data_opens_blocked=True,
        dependencies="previous clean CPU environment plus a copied exact training threadpoolctl distribution",
        threadpoolctl_version=distribution.version,
        copied_dependency_files=copied_dependency,
        new_dependency_resolution=False,
        reproduction_scope="fixed binary development controls, not independent biological evidence",
        scientific_test_labels_read=False,
        public_upload=False,
        wheel_sha256=lab_runtime.sha(wheel),
    )
    lab.write(out / "acceptance.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["wheel", "runs", "dependencies", "out"]:
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    print(json.dumps(check(a.wheel, a.runs, a.dependencies, a.out), indent=2))


if __name__ == "__main__":
    main()
