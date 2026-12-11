"""Installed wheel/archive replay outside checkout; no data/config/research access."""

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
phase="minimal"
forbidden={"minimol.agent_rna","minimol.carbon_lab","minimol.fluoro_data",
    "minimol.stability_router","minimol.stability_evaluated","minimol.stability_holdout",
    "minimol.research","minimol.lab_alpha","transformers","rdkit"}
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if any(fullname==n or fullname.startswith(n+".") for n in forbidden):
            raise AssertionError("research/teacher imports refused: "+fullname)
        if phase=="minimal" and fullname=="minimol.lab_runtime":
            raise AssertionError("training runtime must not be required for standalone inference")
sys.meta_path.insert(0,Guard())
def audit(event,args):
    if event in {"socket.connect","socket.getaddrinfo"}:
        raise AssertionError("network refused")
    if event=="open" and args and isinstance(args[0],(str,bytes)):
        path=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
        blocked=any(path.is_relative_to(checkout/name) for name in ["src","data","configs","artifacts"])
        if blocked and not path.is_relative_to(installation):
            raise AssertionError("original checkout data/config/artifact reads refused")
sys.addaudithook(audit)
import numpy as np
from minimol import stability_runtime as runtime
assert Path(runtime.__file__).resolve().is_relative_to(installation)
package=work/"model"
verified=runtime.verify(package)
records=json.loads((work/"records.json").read_text())
expected=np.load(work/"expected.npy",allow_pickle=False)
values=[]
for start in range(0,len(records),2048):
    values.extend(r["stability_score"] for r in runtime.predict(package,records[start:start+2048]))
error=float(np.max(np.abs(np.asarray(values)-expected)))
assert error<=1e-5,error
assert runtime.inspect(package)["test_now_consumed"]
minimal_imports={n:n in sys.modules for n in ["pandas","sklearn","pyarrow","transformers","rdkit"]}
assert not any(minimal_imports.values()),minimal_imports
distribution=importlib.metadata.distribution("minimol")
assert Path(distribution.locate_file("")).resolve()==installation
entries={e.name:e for e in distribution.entry_points}
def cli(name,args):
    sys.argv=[name]+args
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        entries[name].load()()
    return json.loads(output.getvalue())
example=cli("minimol-stability",["examples"])
(work/"examples.json").write_text(json.dumps(example))
cli_verify=cli("minimol-stability",["verify","--package",str(package)])
ranked=cli("minimol-stability",["rank","--package",str(package),"--input",str(work/"examples.json")])
assert len(ranked)==3 and sorted(r["input_index"] for r in ranked)==[0,1,2]
phase="lab"
lab=cli("minimol-lab",["stability","predict","--package",str(package),"--input",str(work/"examples.json")])
assert lab==runtime.predict(package,example)
origins={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
    if name.startswith("minimol") and getattr(module,"__file__",None)}
assert all(Path(p).is_relative_to(installation) for p in origins.values())
(work/"result.json").write_text(json.dumps(dict(status="PASS",records=len(records),
    max_abs_error=error,verified_parameters=verified["parameters"],
    installed_entrypoints=["minimol-stability","minimol-lab stability"],rank_records=len(ranked),
    checkout_source_configs_data_and_artifacts_blocked=True,network_blocked=True,
    research_teacher_imports_blocked=True,minimal_runtime_heavy_imports=minimal_imports,
    origins=origins,dependencies="Existing system-site packages reused; not a fresh dependency installation",
    test_reassessment=False,new_raw_label_queries=0),indent=2))
"""


def run():
    root = Path("artifacts/stability_portable_v1")
    installation = (root / "installed").resolve()
    source = Path("artifacts/protein_stability_v1/data")
    rows = json.loads((source / "test_rows.json").read_text())
    lock = json.loads((source / "split_lock.json").read_text())
    records = []
    for i, row in enumerate(rows):
        reference = lock["assays"][row["assay"]]["target_seq"]
        sequence = list(reference)
        for mutation in row["mutant"].split(":"):
            pos = int(mutation[1:-1]) - 1
            if sequence[pos] != mutation[0]:
                raise ValueError("frozen input mutation mismatch")
            sequence[pos] = mutation[-1]
        records.append(dict(id=str(i), reference=reference, variant="".join(sequence)))
    archive = root / "minimol-stability-router-96k-portable-v1.tar.gz"
    receipt = json.loads((root / "package_receipt.json").read_text())
    if sha(archive) != receipt["archive_sha256"]:
        raise ValueError("portable archive changed")
    with tempfile.TemporaryDirectory(prefix="minimol-stability-installed-") as name:
        work = Path(name)
        with tarfile.open(archive) as tar:
            if not all(m.isfile() or m.isdir() for m in tar.getmembers()):
                raise ValueError("only plain package files allowed")
            tar.extractall(work, filter="data")
        (work / "minimol-stability-router-96k-portable-v1").rename(work / "model")
        (work / "records.json").write_text(json.dumps(records))
        with np.load(
            "artifacts/stability_holdout_v1/predictions.npz", allow_pickle=False
        ) as frozen:
            np.save(work / "expected.npy", frozen["router"])
        completed = subprocess.run(
            [sys.executable, "-I", "-c", CODE, str(installation), str(work), str(Path.cwd())],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=180,
        )
        (root / "installed_check.stdout.log").write_text(completed.stdout)
        (root / "installed_check.stderr.log").write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError("installed replay failed; see recorded stderr")
        shutil.copyfile(work / "result.json", root / "installed_verification.json")
    result = json.loads((root / "installed_verification.json").read_text())
    result.update(
        checker_sha256=sha(__file__),
        wheel_sha256=sha(root / "dist/minimol-0.1.0-py3-none-any.whl"),
        archive_sha256=sha(archive),
    )
    (root / "installed_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ["status", "records", "max_abs_error", "verified_parameters"]
            }
        )
    )


if __name__ == "__main__":
    run()
