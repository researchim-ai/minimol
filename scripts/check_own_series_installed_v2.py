"""Verify installed-wheel own-series inference with checkout source/data access blocked."""

import argparse
import subprocess
import sys
from pathlib import Path

CODE = r"""
import importlib.abc
import json
import sys
from pathlib import Path
installation, bundle, out, original = [Path(p).resolve() for p in sys.argv[1:]]
sys.path.insert(0,str(installation))
class NoCarbon(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname in {'transformers','minimol.carbon_lab','minimol.teachers.carbon_a','minimol.research'}:
            raise AssertionError('Own-series must not import Carbon or research orchestration')
sys.meta_path.insert(0,NoCarbon())
def audit(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        value=args[0].decode() if isinstance(args[0],bytes) else args[0]
        path=Path(value).resolve()
        if any(path.is_relative_to(original/name) for name in ['src','configs','data']):
            raise AssertionError('Checkout source/config/raw data access refused')
sys.addaudithook(audit)
from minimol import own_series
assert Path(own_series.__file__).resolve().is_relative_to(installation)
from minimol.lab import main
assert main(['series','examples','--root',str(bundle),'--out',str(out)])==0
origins={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
    if name.startswith('minimol') and getattr(module,'__file__',None)}
assert all(Path(p).is_relative_to(installation) for p in origins.values())
(out/'installed-origin.json').write_text(json.dumps(dict(status='PASS',origins=origins,
    checkout_source_configs_and_raw_data_blocked=True,carbon_imports_blocked=True,
    dependencies='existing virtualenv; not a clean dependency installation'),indent=2))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--installation", default="artifacts/own_series_v2/installed")
    p.add_argument("--bundle", default="artifacts/own_series_v2/package")
    p.add_argument("--out", default="artifacts/own_series_v2/installed_acceptance")
    args = p.parse_args()
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            CODE,
            str(Path(args.installation).resolve()),
            str(Path(args.bundle).resolve()),
            str(Path(args.out).resolve()),
            str(Path.cwd()),
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
        timeout=240,
    )
    root = Path(args.out).parent
    (root / "installed_acceptance.stdout.log").write_text(result.stdout)
    (root / "installed_acceptance.stderr.log").write_text(result.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
