"""Complete checks after the recorded clean-install PyArrow compatibility correction."""

import argparse
import json
import subprocess
from pathlib import Path


def complete(root):
    root = Path(root).resolve()
    python = root / "env/bin/python"
    out = root / "corrected-acceptance"
    out.mkdir(exist_ok=False)
    packages = dict(
        series=str(root / "series/minimol-own-extended-v2"),
        megascale=str(root / "megascale/minimol-megascale-residual-42k-evaluated-v1"),
    )

    def run(name, args):
        with (
            (out / (name + ".stdout.log")).open("x") as stdout,
            (out / (name + ".stderr.log")).open("x") as stderr,
        ):
            subprocess.run(
                [str(python), "-I", *args],
                cwd=out,
                check=True,
                stdout=stdout,
                stderr=stderr,
                timeout=180,
            )

    run(
        "compatibility",
        [
            "-c",
            "import numpy,pyarrow,torch; assert numpy.__version__=='1.26.4'; assert pyarrow.__version__=='23.0.0'; assert torch.version.cuda is None",
        ],
    )
    run("pip-check", ["-m", "pip", "check"])
    run(
        "series",
        [
            "-m",
            "minimol.own_series_v2",
            "examples",
            "--root",
            packages["series"],
            "--out",
            str(out / "series"),
        ],
    )
    run("megascale", ["-m", "minimol.megascale_cli", "verify", "--package", packages["megascale"]])
    report = json.loads((out / "series/report.json").read_text())
    mega = json.loads((out / "megascale.stdout.log").read_text())
    assert report["status"] == "PASS" and len(report["jobs"]) == 23 and mega["status"] == "PASS"
    result = dict(
        status="PASS",
        profiles=25,
        series_profiles=23,
        megascale_profiles=2,
        fresh_dependency_install=True,
        packages=packages,
        series_profile_results=report["jobs"],
        initial_attempt_failed=True,
        correction="PyArrow26.0.1 replaced by23.0.0; initial failure retained",
        new_training_fits=0,
        new_target_queries=0,
        public_upload=False,
    )
    with (root / "report.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(dict(status="PASS", profiles=25, corrected_dependency="pyarrow==23.0.0")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("installation")
    complete(p.parse_args().installation)
