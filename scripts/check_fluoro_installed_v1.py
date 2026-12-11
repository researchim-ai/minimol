"""Installed wheel inference with checkout source/config/rawdata and Carbon imports blocked."""

import json
import subprocess
import sys
from pathlib import Path

CODE = r"""
import importlib.abc
import json
import sys
from pathlib import Path
installation,bundle,source_input,output,source_prediction,checkout=[Path(p).resolve() for p in sys.argv[1:]]
sys.path.insert(0,str(installation))
class NoCarbon(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname in {'transformers','minimol.carbon_lab','minimol.teachers.carbon_a','minimol.research'}:
            raise AssertionError('No Carbon/research orchestrator needed')
sys.meta_path.insert(0,NoCarbon())
def audit(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        value=args[0].decode() if isinstance(args[0],bytes) else args[0]
        if any(Path(value).resolve().is_relative_to(checkout/name) for name in ['src','configs','data']):
            raise AssertionError('Checkout source/config/rawdata read refused')
sys.addaudithook(audit)
from minimol.lab import main
assert main(['fluoro','predict','--bundle',str(bundle),'--input',str(source_input),'--out',str(output)])==0
actual=json.loads(output.read_text())
expected=json.loads(source_prediction.read_text())
assert actual==expected
origins={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
    if name.startswith('minimol') and getattr(module,'__file__',None)}
assert all(Path(p).is_relative_to(installation) for p in origins.values())
(output.parent/'installed_verification.json').write_text(json.dumps(dict(status='PASS',
    origins=origins,rows=len(actual['predictions']),cpu_replay_exact=True,
    checkout_source_configs_and_raw_data_blocked=True,carbon_imports_blocked=True,
    clean_dependencies=False),indent=2))
"""


def main():
    root = Path("artifacts/fluoro_transfer_v1").resolve()
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            CODE,
            str(root / "installed"),
            str(root / "run/bundle"),
            str(root / "example.input.json"),
            str(root / "installed_predictions.json"),
            str(root / "cli_predictions.json"),
            str(Path.cwd()),
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
        timeout=120,
    )
    (root / "installed.stdout.log").write_text(result.stdout)
    (root / "installed.stderr.log").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError("installed prototype inference failed; see retained stderr")
    print(
        json.dumps(
            dict(status="PASS", inference="separate installed wheel, same existing dependencies")
        )
    )


if __name__ == "__main__":
    main()
