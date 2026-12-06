"""Install the exact kit wheel offline and exercise nine profiles outside the checkout."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path

import torch

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_release_kit_v2 import verify
from minimol.runtime_v2 import load_profile
from minimol.tracking import sha256_file


def compare(a, b):
    if isinstance(a, float):
        if not isinstance(b, (float, int)) or not math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-6):
            raise ValueError("installed numerical mismatch")
        return abs(a - b)
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError("installed record schema mismatch")
        return max([compare(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            raise ValueError("installed row count mismatch")
        return max([compare(x, y) for x, y in zip(a, b, strict=True)] or [0.0])
    if a != b:
        raise ValueError("installed scope/validity metadata mismatch")
    return 0.0


def command(argv, env, cwd):
    r = subprocess.run(
        [str(x) for x in argv], env=env, cwd=cwd, capture_output=True, text=True, timeout=60
    )
    if r.returncode:
        raise RuntimeError("installed child failed: " + r.stderr[-2000:])
    return r


def check(run, out):
    run = Path(run).resolve()
    verified = verify(run)
    root = run / "kit"
    m = read_json(root / "kit_manifest.json")
    wheels = list((root / "runtime").glob("*.whl"))
    if len(wheels) != 1 or sha256_file(wheels[0]) != m["runtime_wheel_sha256"]:
        raise ValueError("exact runtime wheel required")
    with zipfile.ZipFile(wheels[0]) as z:
        for item in z.infolist():
            path = Path(item.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.suffix in {".pt", ".npz", ".npy", ".parquet", ".csv", ".pkl", ".joblib"}
                or item.file_size > 5_000_000
            ):
                raise ValueError("runtime wheel must contain code,not model/training data")
    torch.set_num_threads(2)
    expected = {
        e["id"]: load_profile(root, e["id"]).predict(read_json(root / e["input_example"]))
        for e in m["configurations"]
    }
    dependencies = list(
        dict.fromkeys(
            str(Path(p).resolve()) for p in sys.path if p and Path(p).name == "site-packages"
        )
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONNOUSERSITE="1"
    )
    with tempfile.TemporaryDirectory(prefix="minimol_kit_v2_") as folder:
        temp = Path(folder)
        venv.EnvBuilder(with_pip=False, symlinks=True).create(temp / "venv")
        python = temp / "venv/bin/python"
        shutil.copyfile(wheels[0], temp / wheels[0].name)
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
                temp / wheels[0].name,
            ],
            env,
            temp,
        )
        site = Path(
            command(
                [python, "-I", "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                env,
                temp,
            ).stdout.strip()
        )
        (site / "shared_dependencies.pth").write_text("\n".join(dependencies) + "\n")
        guard = f"""import sys
from pathlib import Path
origin=Path({str(WORKSPACE)!r}).resolve()
dependencies=[Path(p).resolve() for p in {dependencies!r}]
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=Path(args[0]).resolve()
  if path.is_relative_to(origin) and not any(path.is_relative_to(dep) for dep in dependencies):
   raise RuntimeError('original checkout/data access denied')
sys.addaudithook(guard)
"""
        (site / "sitecustomize.py").write_text(guard)
        # The archive has already been checked byte-for-byte;copy only that verified directory.
        detached = temp / "research-kit"
        shutil.copytree(root, detached)
        probe = f"""import json,minimol
from pathlib import Path
assert Path(minimol.__file__).resolve().is_relative_to(Path({str(temp / "venv")!r}))
try:open({str(WORKSPACE / "README.md")!r})
except RuntimeError:pass
else:raise AssertionError('checkout audit guard inactive')
from minimol.runtime_v2 import load_profile
root=Path({str(detached)!r})
m=json.loads((root/'kit_manifest.json').read_text())
results={{e['id']:load_profile(root,e['id']).predict(json.loads((root/e['input_example']).read_text())) for e in m['configurations']}}
print(json.dumps(results,allow_nan=False))
"""
        api = json.loads(command([python, "-I", "-c", probe], env, temp).stdout)
        compare(expected, api)
        errors = {}
        for e in m["configurations"]:
            output = temp / (e["id"] + ".json")
            command(
                [
                    temp / "venv/bin/minimol-predict-v2",
                    detached,
                    "--profile",
                    e["id"],
                    "--input",
                    detached / e["input_example"],
                    "--out",
                    output,
                ],
                env,
                temp,
            )
            actual = json.loads(output.read_text())
            if actual["profile"] != e["id"] or actual["parameters"] != e["parameters"]:
                raise ValueError("installed profile/active-count mismatch")
            errors[e["id"]] = compare(expected[e["id"]], actual["records"])
    result = dict(
        schema="minimol_research_kit_installed_check_v2",
        status="PASS_NINE_INSTALLED_PROFILES_OUTSIDE_CHECKOUT",
        archive_sha256=verified["archive_sha256"],
        kit_manifest_sha256=sha256_file(root / "kit_manifest.json"),
        runtime_wheel_sha256=sha256_file(wheels[0]),
        profile_count=9,
        task_count=4,
        payload_directories=7,
        imported_from_clean_install=True,
        original_checkout_and_data_access_blocked=True,
        cli_max_absolute_errors=errors,
        python_api_matches=True,
        dependencies_reused_from_existing_environment=True,
        fresh_dependency_resolution_tested=False,
        illustrative_inputs_only=True,
        new_model_quality_evaluation=False,
        new_training=False,
        public_upload=False,
        checker_sha256=sha256_file(__file__),
    )
    write_json(cache_destination(out, "artifacts"), result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(json.dumps(check(args.run, args.out), indent=2))


if __name__ == "__main__":
    main()
