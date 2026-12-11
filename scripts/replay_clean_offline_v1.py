"""Install the hashed dependency wheelhouse in a second clean venv with network refused."""

import argparse
import json
import subprocess
import tarfile
import venv
from pathlib import Path

from install_own_release_v1 import verify
from verify_release_v2 import sha

SHIM = r"""
import runpy,sys
def audit(event,args):
    if event in {"socket.connect","socket.getaddrinfo"}:
        raise AssertionError("offline replay refuses network")
sys.addaudithook(audit)
module=sys.argv[1]
sys.argv=sys.argv[1:]
runpy.run_module(module,run_name="__main__")
"""


def replay(release, lock, wheelhouse, out):
    release, lock, wheelhouse, out = [Path(p).resolve() for p in [release, lock, wheelhouse, out]]
    release, manifest = verify(release)
    if not lock.is_file() or lock.is_symlink() or not wheelhouse.is_dir():
        raise ValueError("existing regular lock and wheelhouse required")
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in [release, lock, wheelhouse]):
        raise ValueError("output must be separate from release/lock/wheelhouse")
    wheel = release / manifest["assets"]["wheel"]["name"]
    out.mkdir(parents=True, exist_ok=False)
    packages = {}
    for role in ["series", "megascale"]:
        asset = manifest["assets"][role]
        folder = out / role
        folder.mkdir()
        with tarfile.open(release / asset["name"]) as tar:
            tar.extractall(folder, filter="data")
        packages[role] = str(folder / asset["archive_root"])
    venv.EnvBuilder(with_pip=True, system_site_packages=False).create(out / "env")
    python = out / "env/bin/python"

    def run(name, module, args):
        with (
            (out / (name + ".stdout.log")).open("x") as stdout,
            (out / (name + ".stderr.log")).open("x") as stderr,
        ):
            subprocess.run(
                [str(python), "-I", "-c", SHIM, module, *args],
                cwd=out,
                stdout=stdout,
                stderr=stderr,
                check=True,
                timeout=240,
            )

    run(
        "dependencies",
        "pip",
        [
            "install",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            "--require-hashes",
            "-r",
            str(lock),
        ],
    )
    run("wheel", "pip", ["install", "--no-index", "--no-deps", str(wheel)])
    run("pip-check", "pip", ["check"])
    run(
        "series",
        "minimol.own_series_v2",
        ["examples", "--root", packages["series"], "--out", str(out / "series-replay")],
    )
    run("megascale", "minimol.megascale_cli", ["verify", "--package", packages["megascale"]])
    result = json.loads((out / "series-replay/report.json").read_text())
    mega = json.loads((out / "megascale.stdout.log").read_text())
    assert result["status"] == "PASS" and len(result["jobs"]) == 23 and mega["status"] == "PASS"
    report = dict(
        status="PASS",
        profiles=25,
        series_profiles=23,
        megascale_profiles=2,
        series_profile_results=result["jobs"],
        fresh_dependency_install=True,
        offline=True,
        network_audit_blocked=True,
        system_site_packages=False,
        new_training_fits=0,
        new_target_queries=0,
        public_upload=False,
        model_packages_reused_without_modification=True,
        packages=packages,
        release_sha256=sha(release / "release.json"),
        dependency_lock_sha256=sha(lock),
        runtime_wheel_sha256=sha(wheel),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="PASS", profiles=25, network_blocked=True)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release")
    p.add_argument("--lock", required=True)
    p.add_argument("--wheelhouse", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    replay(a.release, a.lock, a.wheelhouse, a.out)


if __name__ == "__main__":
    main()
