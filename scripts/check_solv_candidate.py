"""Relocated Solv inference, full validation CPU/GPU parity and descriptive profile."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_solv_data import load
from minimol.solv_inference import predict
from minimol.tracking import sha256_file

PROBE = '''import json,sys,time,resource
from pathlib import Path
import numpy as np
import torch
from minimol.solv_inference import predict
workspace=Path(sys.argv[3]).resolve()
def deny(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=Path(args[0]).resolve()
  if any(path.is_relative_to(workspace/p) for p in ['data','artifacts']):
   raise RuntimeError('dataset/artifact access blocked: '+str(path))
sys.addaudithook(deny)
torch.set_num_threads(2)
rows=json.loads(Path(sys.argv[2]).read_text())
invalid=predict(sys.argv[1],rows[:2]+[dict(smiles='invalid'),dict(smiles='C'*257)])
assert len(invalid)==4 and invalid[2]['fallback']=='fixed_train_median'
assert invalid[3]['reason']=='over_atom_bound'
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
    parser.add_argument("--run", default="artifacts/solv_models_v1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = WORKSPACE / args.run
    _, parts = load(str(root / "data"))
    torch.set_num_threads(2)
    rows = [dict(smiles=str(s)) for s in parts["validation"].canonical]
    results = {}
    for mode in ["single", "ensemble"]:
        bundle = root / f"export_{mode}_agent_run/bundle"
        manifest = read_json(bundle / "report.json")
        expected = []
        for member in manifest["members"]:
            name = f"{manifest['family']}_{manifest['size']}_{member['seed']}_validation.npz"
            folder = "confirmation" if member["seed"] == 47 else "screen"
            with np.load(root / folder / name, allow_pickle=False) as arrays:
                if not np.array_equal(arrays["source_row"], parts["validation"].source_row):
                    raise ValueError("validation alignment changed")
                expected.append(arrays["prediction"])
        expected = np.mean(expected, axis=0)
        actual = np.array([r["value"] for r in predict(bundle, rows)])
        error = float(np.abs(expected - actual).max())
        if error > 1e-5:
            raise ValueError(f"CPU/GPU validation parity failed: {error}")
        with tempfile.TemporaryDirectory(prefix="minimol_solv_isolated_") as folder:
            temp = Path(folder)
            shutil.copytree(bundle, temp / "bundle")
            (temp / "records.json").write_text(json.dumps(rows[:256]))
            (temp / "probe.py").write_text(PROBE)
            env = os.environ.copy()
            env.update(PYTHONPATH=str(WORKSPACE / "src"), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
            proc = subprocess.run([str(WORKSPACE / ".venv/bin/python"), str(temp / "probe.py"),
                                   str(temp / "bundle"), str(temp / "records.json"), str(WORKSPACE)],
                                  cwd=temp, capture_output=True, text=True, env=env, timeout=120)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            result = json.loads(proc.stdout)
        result.update(cpu_gpu_validation_max_abs_error=error, parameters=manifest["parameters"],
                      bundle_report_sha256=sha256_file(bundle / "report.json"),
                      payload_bytes=sum(p.stat().st_size for p in bundle.iterdir()))
        results[mode] = result
    report = dict(status="PASS", bundles=results, validation_rows=len(rows), runtime_dependencies_in_payload=False,
                  checker_sha256=sha256_file(__file__), test_outcomes_read=False)
    write_json(cache_destination(args.out, "artifacts"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
