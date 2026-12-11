"""Relocated source-checkout acceptance using existing dependencies; not clean-machine install."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from minimol.agent_rna import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="artifacts/lab_alpha_v1/relocation")
    args = p.parse_args()
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    checkout = Path.cwd().resolve()
    stage = root / "checkout"
    stage.mkdir()
    shutil.copytree(
        checkout / "src/minimol",
        stage / "src/minimol",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(checkout / "configs", stage / "configs")
    asset = "artifacts/csv_lab_v2/inputs/cyp3a4_substrate_carbonmangels.csv"
    target = stage / asset
    target.parent.mkdir(parents=True)
    shutil.copyfile(checkout / asset, target)
    code = """
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'src'))
from minimol import lab_alpha
assert Path(lab_alpha.__file__).resolve().is_relative_to(Path(sys.argv[1]))
assert lab_alpha.WORKSPACE.resolve()==Path(sys.argv[1])
root=Path(sys.argv[1])/'artifacts/relocated-study'
lab_alpha.create('molecules',root,Path(sys.argv[1])/'configs/lab/alpha_v1.json')
assert lab_alpha.run(root)['status']=='SUCCEEDED'
proof=lab_alpha.verify(root)
(root.parent/'relocation-proof.json').write_text(json.dumps(proof,indent=2))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(stage)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=240,
    )
    (root / "stdout.log").write_text(result.stdout)
    (root / "stderr.log").write_text(result.stderr)
    report = dict(
        status="PASS" if result.returncode == 0 else "FAIL",
        exit_code=result.returncode,
        source_origin_checked=True,
        dependencies="existing virtualenv, not freshly installed",
        original_weights_required=False,
        independent_agent_evaluated=False,
        csv_sha256=sha(target),
        script_sha256=sha(__file__),
        scope="Relocated source checkout with source/data paths changed, isolated parent interpreter and native subprocess workflow",
    )
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
