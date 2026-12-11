"""Verify local own-model assets, install into a new environment, and replay examples."""

import argparse
import json
import subprocess
import sys
import sysconfig
import tarfile
import venv
from pathlib import Path

sys.dont_write_bytecode = True

from verify_release_v2 import members, sha  # noqa: E402


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def verify(root):
    root = Path(root).resolve()
    if (root / "release.json").is_symlink():
        raise ValueError("manifest symlink refused")
    m = json.loads((root / "release.json").read_text())
    required = {"wheel", "series", "megascale", "installer", "verifier", "requirements", "guide"}
    if m["schema"] != "minimol_own_install_release_v1" or set(m["assets"]) != required:
        raise ValueError("exact own release asset contract required")
    names = set()
    for role, a in m["assets"].items():
        name = a["name"]
        if Path(name).name != name or name in {".", "..", "release.json"} or name in names:
            raise ValueError("unique plain asset filenames required")
        names.add(name)
        p = root / name
        if (
            p.is_symlink()
            or not p.is_file()
            or p.stat().st_size != a["bytes"]
            or sha(p) != a["sha256"]
        ):
            raise ValueError("release asset changed: " + role)
        if role in {"series", "megascale"}:
            members(p, a["archive_root"])
    if {p.name for p in root.iterdir()} != names | {"release.json"}:
        raise ValueError("unexpected release assets")
    if sha(__file__) != m["assets"]["installer"]["sha256"]:
        raise ValueError("run the installer shipped in this release")
    return root, m


def install(root, destination, *, system_site_packages=False):
    root, m = verify(root)
    out = Path(destination).resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError("installation must be separate from release assets")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "started.json", dict(release_sha256=sha(root / "release.json")))
    try:
        packages = {}
        for role in ["series", "megascale"]:
            asset = m["assets"][role]
            folder = out / role
            folder.mkdir()
            with tarfile.open(root / asset["name"]) as tar:
                # Whole archive listing and limits already checked before out creation.
                tar.extractall(folder, filter="data")
            packages[role] = folder / asset["archive_root"]
        venv.EnvBuilder(with_pip=True, system_site_packages=system_site_packages).create(
            out / "env"
        )
        if system_site_packages and sys.prefix != sys.base_prefix:
            # A new venv inherits the base, not packages installed in its caller venv.
            # Add the package directory without executing the caller's .pth files.
            caller_site = Path(sysconfig.get_path("purelib")).resolve()
            env_site = (
                out
                / "env/lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            )
            (env_site / "minimol-reused-dependencies.pth").write_text(str(caller_site) + "\n")
        python = out / "env/bin/python"

        def run(name, args, timeout=240):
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
                    timeout=timeout,
                )

        if not system_site_packages:
            run(
                "dependencies",
                [
                    "-m",
                    "pip",
                    "install",
                    "--extra-index-url",
                    "https://download.pytorch.org/whl/cpu",
                    "-r",
                    str(root / m["assets"]["requirements"]["name"]),
                ],
                timeout=900,
            )
        run(
            "wheel", ["-m", "pip", "install", "--no-deps", str(root / m["assets"]["wheel"]["name"])]
        )
        if not system_site_packages:
            run("pip-check", ["-m", "pip", "check"])
        run(
            "series",
            [
                "-m",
                "minimol.own_series_v2",
                "examples",
                "--root",
                str(packages["series"]),
                "--out",
                str(out / "series-replay"),
            ],
        )
        run(
            "megascale-verify",
            ["-m", "minimol.megascale_cli", "verify", "--package", str(packages["megascale"])],
        )
        run(
            "megascale-examples",
            ["-m", "minimol.megascale_cli", "examples", "--out", str(out / "megascale-input.json")],
        )
        for profile in ["candidate", "ridge"]:
            run(
                "megascale-" + profile,
                [
                    "-m",
                    "minimol.lab",
                    "megascale",
                    "predict",
                    "--package",
                    str(packages["megascale"]),
                    "--input",
                    str(out / "megascale-input.json"),
                    "--profile",
                    profile,
                    "--out",
                    str(out / (profile + ".json")),
                ],
            )
        series = json.loads((out / "series-replay/report.json").read_text())
        mega = json.loads((out / "megascale-verify.stdout.log").read_text())
        if series["status"] != "PASS" or len(series["jobs"]) != 23 or mega["status"] != "PASS":
            raise ValueError("all expected profiles must pass")
        run(
            "environment",
            [
                "-c",
                "import importlib.metadata as m,json,sys; print(json.dumps(dict(python=sys.version,executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,dependencies={n:m.version(n) for n in ['numpy','torch','pandas','pyarrow','scipy','scikit-learn','rdkit','threadpoolctl']}),indent=2))",
            ],
        )
        result = dict(
            status="PASS",
            profiles=25,
            series_profiles=23,
            megascale_profiles=2,
            series_profile_results=series["jobs"],
            optional_bbb_gain_confirmed=False,
            dependencies="existing caller-venv and system-site packages reused"
            if system_site_packages
            else "installed into isolated venv",
            fresh_dependency_install=not system_site_packages,
            release_sha256=sha(root / "release.json"),
            packages={k: str(v) for k, v in packages.items()},
            scientific_quality_changed=False,
            new_fits=0,
            new_target_queries=0,
            public_upload=False,
            default_series_promoted=False,
        )
        write(out / "report.json", result)
        return result
    except Exception as error:
        write(
            out / "failure.json",
            dict(status="FAILED", error_type=type(error).__name__, preserve_partial_install=True),
        )
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release")
    p.add_argument("--out")
    p.add_argument(
        "--system-site-packages",
        action="store_true",
        help="Explicitly reuse existing dependencies; not a clean dependency install",
    )
    a = p.parse_args()
    if a.out:
        result = install(a.release, a.out, system_site_packages=a.system_site_packages)
    else:
        _, m = verify(a.release)
        result = dict(status="VERIFIED", assets=len(m["assets"]), installation_performed=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
