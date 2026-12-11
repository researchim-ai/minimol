"""Replay both evaluated profiles from a relocated archive and installed wheel."""

import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from minimol.stability_runtime import sha

CODE = r"""
import contextlib
import importlib.abc
import importlib.metadata
import io
import json
import sys
from pathlib import Path
installation, work, checkout = [Path(p).resolve() for p in sys.argv[1:]]
sys.path.insert(0,str(installation))
phase="ridge"
forbidden={"minimol.research","minimol.carbon_lab","minimol.lab_alpha",
    "minimol.megascale_holdout","minimol.megascale_training","minimol.megascale_data",
    "transformers","rdkit"}
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if any(fullname==n or fullname.startswith(n+".") for n in forbidden):
            raise AssertionError("research/teacher imports refused: "+fullname)
        if phase=="ridge" and (fullname=="torch" or fullname.startswith("torch.")):
            raise AssertionError("Ridge must not import Torch")
sys.meta_path.insert(0,Guard())
def audit(event,args):
    if event in {"socket.connect","socket.getaddrinfo"}:
        raise AssertionError("network refused")
    if event=="open" and args and isinstance(args[0],(str,bytes)):
        path=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
        if any(path.is_relative_to(checkout/n) for n in ["src","data","configs","artifacts"]):
            if not path.is_relative_to(installation):
                raise AssertionError("checkout source/data/config/artifacts refused")
sys.addaudithook(audit)
import numpy as np
from minimol import megascale_cli as cli, megascale_evaluated as runtime
assert Path(runtime.__file__).resolve().is_relative_to(installation)
package=work/"model"
records=json.loads((work/"records.json").read_text())
errors={}
for profile in ["ridge","candidate"]:
    phase=profile
    expected=np.load(work/(profile+".npy"),allow_pickle=False)
    values=[]
    for start in range(0,len(records),2048):
        rows=runtime.predict(package,records[start:start+2048],profile)
        assert all(r["new_test_assessed"] and r["new_test_now_consumed"] for r in rows)
        assert [r["id"] for r in rows]==[r["id"] for r in records[start:start+2048]]
        values.extend(r["stability_score"] for r in rows)
    errors[profile]=float(np.max(np.abs(np.asarray(values)-expected)))
    assert errors[profile]<=1e-5,errors
    if profile=="ridge":
        assert "torch" not in sys.modules
heavy={n:n in sys.modules for n in ["pandas","sklearn","pyarrow","transformers","rdkit"]}
assert not any(heavy.values()),heavy
distribution=importlib.metadata.distribution("minimol")
assert Path(distribution.locate_file("")).resolve()==installation
entries={e.name:e for e in distribution.entry_points}
def call(name,args):
    sys.argv=[name]+args
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        entries[name].load()()
    return json.loads(output.getvalue())
example=call("minimol-megascale",["examples"])
(work/"example.json").write_text(json.dumps(example))
assert call("minimol-megascale",["verify","--package",str(package)])["status"]=="PASS"
assert call("minimol-megascale",["inspect","--package",str(package)])["model"]["new_test_now_consumed"]
for profile in ["candidate","ridge"]:
    args=["predict","--package",str(package),"--input",str(work/"example.json"),"--profile",profile]
    assert call("minimol-megascale",args)==runtime.predict(package,example,profile)
    assert call("minimol-lab",["megascale"]+args)==runtime.predict(package,example,profile)
origins={n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items()
    if n.startswith("minimol") and getattr(m,"__file__",None)}
assert all(Path(p).is_relative_to(installation) for p in origins.values())
(work/"result.json").write_text(json.dumps(dict(status="PASS",records=len(records),
    max_abs_errors=errors,profiles={"candidate":42077,"ridge":602},
    installed_entrypoints=["minimol-megascale","minimol-lab megascale"],
    checkout_source_configs_data_artifacts_blocked=True,network_blocked=True,
    ridge_torch_import_blocked=True,standalone_heavy_imports=heavy,origins=origins,
    dependencies="Existing system-site packages reused; not a fresh dependency installation",
    training_fits=0,test_reassessment=False,new_raw_label_queries=0),indent=2))
"""


def run():
    root = Path("artifacts/megascale_installed_v1")
    installation = (root / "installed").resolve()
    source = Path("artifacts/megascale_evaluated_v1")
    receipt = json.loads((source / "package_receipt.json").read_text())
    archive = Path(receipt["archive"])
    if sha(archive) != receipt["archive_sha256"]:
        raise ValueError("evaluated archive changed")
    protocol = Path("configs/research/megascale_holdout_v1.json")
    c = json.loads(protocol.read_text())
    test = Path(c["out"])
    proof = json.loads((test / "prediction_lock.json").read_text())
    if (
        proof["protocol_sha256"] != sha(protocol)
        or proof["input_lock_sha256"] != sha(test / "input_lock.json")
        or proof["predictions_sha256"] != sha(test / "predictions.npz")
        or c["pins"][c["split_lock"]] != sha(c["split_lock"])
    ):
        raise ValueError("frozen replay inputs/predictions changed")
    rows = json.loads((test / "input_lock.json").read_text())["rows"]
    lock = json.loads(Path(c["split_lock"]).read_text())
    records = [
        dict(
            id=str(i),
            reference=lock["references"][row["reference_id"]]["reference"],
            variant=row["variant"],
        )
        for i, row in enumerate(rows)
    ]
    with tempfile.TemporaryDirectory(prefix="minimol-megascale-installed-") as name:
        work = Path(name)
        with tarfile.open(archive) as tar:
            if not all(m.isfile() or m.isdir() for m in tar.getmembers()):
                raise ValueError("only plain package files allowed")
            tar.extractall(work, filter="data")
        (work / "minimol-megascale-residual-42k-evaluated-v1").rename(work / "model")
        (work / "records.json").write_text(json.dumps(records))
        with np.load(test / "predictions.npz", allow_pickle=False) as frozen:
            for profile in ["candidate", "ridge"]:
                np.save(work / (profile + ".npy"), frozen[profile])
        completed = subprocess.run(
            [sys.executable, "-I", "-c", CODE, str(installation), str(work), str(Path.cwd())],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=180,
        )
        (root / "check.stdout.log").write_text(completed.stdout)
        (root / "check.stderr.log").write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError("installed replay failed; see recorded stderr")
        shutil.copyfile(work / "result.json", root / "verification.json")
    result = json.loads((root / "verification.json").read_text())
    result.update(
        checker_sha256=sha(__file__),
        wheel_sha256=sha(root / "dist/minimol-0.1.0-py3-none-any.whl"),
        archive_sha256=sha(archive),
    )
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ["status", "records", "max_abs_errors"]}))


if __name__ == "__main__":
    run()
