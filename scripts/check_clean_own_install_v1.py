"""Verify dependency isolation and freeze resolved versions from an own-model installation."""

import argparse
import json
import subprocess
from pathlib import Path

CODE = r"""
import importlib.metadata as metadata
import json
import sys
from pathlib import Path
prefix=Path(sys.prefix).resolve()
assert prefix!=Path(sys.base_prefix).resolve()
cfg=(prefix/"pyvenv.cfg").read_text().lower()
assert "include-system-site-packages = false" in cfg
packages={}
for d in metadata.distributions():
    location=Path(d.locate_file("")).resolve()
    assert location.is_relative_to(prefix),(d.metadata["Name"],str(location))
    packages[d.metadata["Name"]]=d.version
assert not any("minimol-reused-dependencies.pth" in str(p) for p in prefix.rglob("*.pth"))
from minimol import own_series_v2, megascale_cli
import torch, rdkit
assert torch.version.cuda is None,"CPU Torch required"
origins={m.__name__:str(Path(m.__file__).resolve()) for m in [own_series_v2,megascale_cli,torch,rdkit]}
assert all(Path(p).is_relative_to(prefix) for p in origins.values())
print(json.dumps(dict(status="PASS",python=sys.version,executable=sys.executable,
    prefix=str(prefix),base_prefix=sys.base_prefix,all_distributions_inside_venv=True,
    system_site_packages=False,cuda_runtime=None,packages=packages,origins=origins),indent=2))
"""


def check(installation, out):
    installation, out = Path(installation).resolve(), Path(out).resolve()
    report = json.loads((installation / "report.json").read_text())
    if (
        report["status"] != "PASS"
        or not report["fresh_dependency_install"]
        or report["profiles"] != 25
    ):
        raise ValueError("completed clean25profile installation required")
    out.mkdir(parents=True, exist_ok=False)
    result = subprocess.run(
        [str(installation / "env/bin/python"), "-I", "-c", CODE],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    (out / "isolation.json").write_text(result.stdout)
    data = json.loads(result.stdout)
    lines = sorted(
        f"{name}=={version}"
        for name, version in data["packages"].items()
        if name.lower() not in {"minimol", "pip"}
    )
    (out / "requirements-resolved.txt").write_text("\n".join(lines) + "\n")
    (out / "installation-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="PASS", dependencies=len(lines), profiles=25, cpu_only=True)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("installation")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    check(a.installation, a.out)


if __name__ == "__main__":
    main()
