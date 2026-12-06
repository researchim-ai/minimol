"""CPU/GPU validation parity and relocated dataset-blocked B3DB inference check."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from minimol.b3db_inference import predict
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import load
from minimol.tracking import sha256_file

PROBE = '''import json,sys,time,resource
from pathlib import Path
import numpy as np
import torch
from minimol.b3db_inference import predict
workspace=Path(sys.argv[3]).resolve()
def deny(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=Path(args[0]).resolve()
  if any(path.is_relative_to(workspace/p) for p in ['data','artifacts']):
   raise RuntimeError('dataset/artifact access blocked: '+str(path))
sys.addaudithook(deny)
torch.set_num_threads(2)
rows=json.loads(Path(sys.argv[2]).read_text())
valid=predict(sys.argv[1],rows[:2]+[dict(smiles='invalid'),dict(smiles='C'*257)])
assert valid[2]['probability'] is None and valid[3]['reason']=='over_atom_bound'
profiles=[]
for n in [1,32,256]:
 sample=(rows*((n+len(rows)-1)//len(rows)))[:n]
 predict(sys.argv[1],sample)
 times=[]
 for _ in range(3):
  start=time.perf_counter(); result=predict(sys.argv[1],sample);times.append(time.perf_counter()-start)
  assert len(result)==n
 profiles.append(dict(batch=n,p50_seconds=float(np.median(times)),p95_seconds=float(np.quantile(times,.95)),repeats=3))
print(json.dumps(dict(status='PASS',workspace_data_artifacts_blocked_during_prediction=True,profiles=profiles,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='stateless CPU API,includes loading and featurization;3repeats descriptive,not stable production p95')))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="artifacts/b3db_models_v1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = WORKSPACE / args.run
    bundle = root / "export_agent_run/bundle"
    torch.set_num_threads(2)
    _, parts = load(str(root / "data"), ("validation",))
    rows = [dict(smiles=str(s)) for s in parts["validation"]["smiles"]]
    actual = predict(bundle, rows)
    manifest = read_json(bundle / "report.json")
    member = f"{manifest['family']}_{manifest['size']}_11_validation.npz"
    with np.load(root / "screen" / member, allow_pickle=False) as arrays:
        reference = arrays["prediction"]
        if not np.array_equal(arrays["entity_id"], parts["validation"]["entity_id"]):
            raise ValueError("parity reference alignment changed")
    values = np.array([[r["probability"], r["logbb"]] for r in actual])
    error = float(np.abs(values - reference).max())
    if error > 1e-5:
        raise ValueError(f"CPU/GPU parity failed: {error}")
    with tempfile.TemporaryDirectory(prefix="minimol_b3db_isolated_") as folder:
        temp = Path(folder)
        shutil.copytree(bundle, temp / "bundle")
        (temp / "records.json").write_text(json.dumps(rows[:256]))
        (temp / "probe.py").write_text(PROBE)
        env = os.environ.copy()
        env.update(PYTHONPATH=str(WORKSPACE / "src"), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        proc = subprocess.run([str(WORKSPACE / ".venv/bin/python"), str(temp / "probe.py"),
                               str(temp / "bundle"), str(temp / "records.json"), str(WORKSPACE)],
                              capture_output=True, text=True, cwd=temp, env=env, timeout=120)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-2000:])
        result = json.loads(proc.stdout)
    result.update(validation_rows=len(rows), cpu_vs_training_gpu_max_abs_error=error,
                  bundle_report_sha256=sha256_file(bundle / "report.json"),
                  payload_bytes=sum(p.stat().st_size for p in bundle.iterdir()),
                  runtime_dependency_bytes_not_included=True, checker_sha256=sha256_file(__file__))
    write_json(cache_destination(args.out, "artifacts"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
