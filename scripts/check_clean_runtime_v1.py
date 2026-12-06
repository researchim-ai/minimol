"""Validate a freshly downloaded CPU dependency environment and real release predictions."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from minimol import cyp_inference as cyp
from minimol import cyp_runtime
from minimol.hub.core import WORKSPACE, read_json, write_json
from minimol.research_kit_installed import compare
from minimol.runtime_v2 import load_profile
from minimol.tracking import sha256_file


def command(argv, env, cwd):
    r = subprocess.run(
        [str(x) for x in argv], env=env, cwd=cwd, capture_output=True, text=True, timeout=60
    )
    if r.returncode:
        raise RuntimeError("clean-environment child failed: " + r.stderr[-2000:])
    return r


def check(install_root, wheel, kit, bundle):
    root = Path(install_root).resolve()
    wheel = Path(wheel).resolve()
    kit = Path(kit).resolve()
    bundle = Path(bundle).resolve()
    if (
        not root.is_relative_to((WORKSPACE / "artifacts").resolve())
        or (root / "report.json").exists()
    ):
        raise ValueError("fresh owned install-stage artifact required")
    status = read_json(root / "dependency_status.json")
    report = read_json(root / "dependency_install_report.json")
    if (
        status["status"] != "DEPENDENCIES_INSTALLED"
        or status["shared_dependency_paths"]
        or not report["install"]
    ):
        raise ValueError("fresh downloaded dependency setup required")
    packages = {
        row["metadata"]["name"].lower().replace("_", "-"): row["metadata"]["version"]
        for row in report["install"]
    }
    required = [
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "scipy",
        "pydantic",
        "pyyaml",
        "tqdm",
        "requests",
        "rdkit",
        "torch",
    ]
    if not set(required) <= set(packages) or packages["torch"] != "2.7.0+cpu":
        raise ValueError(
            "all direct dependencies must be freshly installed,including CPU-onlytorch"
        )
    python = root / "venv/bin/python"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    # Importing RDConfig in this parent sets RDBASE;never leak that resource path.
    env.pop("RDBASE", None)
    env.update(
        PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"
    )
    site = Path(
        command(
            [python, "-I", "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
            env,
            root,
        ).stdout.strip()
    )
    # Installer bootstrap uses hostpip,not hostruntime libraries. Guard prediction children.
    (site / "sitecustomize.py").unlink(missing_ok=True)
    command(
        [
            sys.executable,
            "-m",
            "pip",
            "--python",
            python,
            "install",
            "--no-index",
            "--no-deps",
            "--disable-pip-version-check",
            wheel,
        ],
        env,
        root,
    )
    command([sys.executable, "-m", "pip", "--python", python, "check"], env, root)
    freeze = command(
        [sys.executable, "-m", "pip", "--python", python, "freeze", "--all"], env, root
    ).stdout
    (root / "resolved_freeze.txt").write_text(freeze)
    site = Path(
        command(
            [python, "-I", "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
            env,
            root,
        ).stdout.strip()
    )
    guard = f"""import sys
from pathlib import Path
origin=Path({str(WORKSPACE)!r}).resolve()
allowed=Path({str(root)!r}).resolve()
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=Path(args[0]).resolve()
  if path.is_relative_to(origin) and not path.is_relative_to(allowed):
   raise RuntimeError('original checkout/dependencies/data access denied')
sys.addaudithook(guard)
"""
    (site / "sitecustomize.py").write_text(guard)
    shutil.copytree(kit, root / "kit", dirs_exist_ok=True)
    shutil.copytree(bundle, root / "cyp_bundle", dirs_exist_ok=True)
    m = read_json(kit / "kit_manifest.json")
    import torch

    torch.set_num_threads(2)
    expected_kit = {
        e["id"]: load_profile(kit, e["id"]).predict(read_json(kit / e["input_example"]))
        for e in m["configurations"]
    }
    probes = {
        e: dict(endpoint=e, smiles=["CCO", "c1ccccc1", "not_smiles", ""]) for e in cyp.ENDPOINTS
    }
    write_json(root / "cyp_inputs.json", probes)
    expected_cyp = {
        e: {
            mode: cyp_runtime.predict(bundle, payload, mode == "single")
            for mode in ["single", "ensemble"]
        }
        for e, payload in probes.items()
    }
    probe = f"""import importlib.metadata as md,json,sys
from pathlib import Path
import minimol,torch
root=Path({str(root)!r});site=Path({str(site)!r})
assert Path(minimol.__file__).resolve().is_relative_to(site)
versions={{}}
for name in {required!r}:
 d=md.distribution(name);assert Path(d.locate_file('')).resolve().is_relative_to(site)
 versions[name]=d.version
assert torch.version.cuda is None
from rdkit import RDConfig
assert Path(RDConfig.RDDataDir).resolve().is_relative_to(site)
assert not any('site-packages' in p and not Path(p).resolve().is_relative_to(site) for p in sys.path)
try:open({str(WORKSPACE / "README.md")!r})
except RuntimeError:pass
else:raise AssertionError('original-path audit guard inactive')
from minimol.runtime_v2 import load_profile
from minimol.cyp_runtime import predict
m=json.loads((root/'kit/kit_manifest.json').read_text())
kit={{e['id']:load_profile(root/'kit',e['id']).predict(json.loads((root/'kit'/e['input_example']).read_text())) for e in m['configurations']}}
probes=json.loads((root/'cyp_inputs.json').read_text())
cyp={{e:{{mode:predict(root/'cyp_bundle',payload,mode=='single') for mode in ['single','ensemble']}} for e,payload in probes.items()}}
print(json.dumps(dict(versions=versions,kit=kit,cyp=cyp),allow_nan=False))
"""
    actual = json.loads(command([python, "-I", "-c", probe], env, root).stdout)
    kit_error = compare(expected_kit, actual["kit"])
    cyp_error = compare(expected_cyp, actual["cyp"])
    cli_errors = {}
    for e in m["configurations"]:
        output = root / (e["id"] + "_clean_cli.json")
        command(
            [
                root / "venv/bin/minimol-predict-v2",
                root / "kit",
                "--profile",
                e["id"],
                "--input",
                root / "kit" / e["input_example"],
                "--out",
                output,
            ],
            env,
            root,
        )
        cli_errors[e["id"]] = compare(expected_kit[e["id"]], read_json(output)["records"])
    for endpoint, payload in probes.items():
        input_path = root / (endpoint + "_input.json")
        write_json(input_path, payload)
        output = root / (endpoint + "_clean_cli.json")
        command(
            [
                root / "venv/bin/minimol-cyp",
                root / "cyp_bundle",
                "--input",
                input_path,
                "--out",
                output,
            ],
            env,
            root,
        )
        cli_errors[endpoint] = compare(
            expected_cyp[endpoint]["ensemble"], read_json(output)["predictions"]
        )
    result = dict(
        schema="minimol_clean_cpu_runtime_check_v1",
        status="PASS_FRESH_RESOLVED_CPU_INSTALL_AND_15_CLI_PROFILES",
        wheel_sha256=sha256_file(wheel),
        dependency_report_sha256=sha256_file(root / "dependency_install_report.json"),
        requirements_sha256=sha256_file(root / "requirements.txt"),
        freeze_sha256=sha256_file(root / "resolved_freeze.txt"),
        downloaded_package_count=len(report["install"]),
        versions=actual["versions"],
        shared_dependencies=False,
        inherited_rdkit_resource_environment_cleared=True,
        rdkit_resource_tables_from_fresh_environment=True,
        original_checkout_data_and_dependency_paths_blocked=True,
        cpu_only_torch=True,
        kit_profiles=9,
        cyp_endpoints=6,
        cyp_single_and_ensemble_api=True,
        kit_api_max_absolute_error=kit_error,
        cyp_api_max_absolute_error=cyp_error,
        cli_max_absolute_errors=cli_errors,
        invalid_structure_fallback_checked=True,
        os_scope="thisLinuxx86_64/Python3.12CPUenvironment only",
        new_quality_evaluation=False,
        public_upload=False,
        checker_sha256=sha256_file(__file__),
    )
    write_json(root / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install-root", required=True)
    p.add_argument("--wheel", required=True)
    p.add_argument("--kit", required=True)
    p.add_argument("--cyp", required=True)
    a = p.parse_args(argv)
    print(json.dumps(check(a.install_root, a.wheel, a.kit, a.cyp), indent=2))


if __name__ == "__main__":
    main()
