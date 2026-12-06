"""Rank-trained GB1 relocated inference, GPU validation replay, and CPU profile."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import gb1_rank_inference as native
from minimol import research_gb1 as gb1
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

PROBE = '''import json,sys,time,resource
from pathlib import Path
import numpy as np
import torch
from minimol.gb1_rank_inference import predict
workspace=Path(sys.argv[3]).resolve()
def deny(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=Path(args[0]).resolve()
  if any(path.is_relative_to(workspace/p) for p in ['data','artifacts']):
   raise RuntimeError('dataset/artifact access blocked: '+str(path))
sys.addaudithook(deny)
torch.set_num_threads(2)
rows=json.loads(Path(sys.argv[2]).read_text())
meta=json.loads((Path(sys.argv[1])/'report.json').read_text())
short=dict(assay_id=meta['assay_id'],amino_acids='VDGV')
full=dict(assay_id=meta['assay_id'],sequence=meta['reference'])
assert predict(sys.argv[1],[short])[0]['prediction']==predict(sys.argv[1],[full])[0]['prediction']
for bad in [dict(assay_id=meta['assay_id'],amino_acids='AXAA'),dict(assay_id='other',amino_acids='VDGV')]:
 try:predict(sys.argv[1],[bad])
 except ValueError:pass
 else:raise AssertionError('unsupported assay/input accepted')
profiles=[]
for n in [1,32,256]:
 sample=(rows*((n+len(rows)-1)//len(rows)))[:n];predict(sys.argv[1],sample);times=[]
 for _ in range(3):
  start=time.perf_counter(); result=predict(sys.argv[1],sample);times.append(time.perf_counter()-start)
  assert len(result)==n
 profiles.append(dict(batch=n,p50_seconds=float(np.median(times)),p95_seconds=float(np.quantile(times,.95)),repeats=3))
print(json.dumps(dict(status='PASS',workspace_data_artifacts_blocked_during_prediction=True,profiles=profiles,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='stateless CPU API,includes loading and featurization;3repeats descriptive,not stable production p95')))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = WORKSPACE / "artifacts/gb1_rank_v1"
    protocol = read_json(WORKSPACE / "configs/research/protein_gb1_protocol_v1.json")
    data = WORKSPACE / protocol["data"]
    metadata = read_json(data / "report.json")
    if sha256_file(data / "validation.parquet") != metadata["files"]["validation.parquet"]:
        raise ValueError("validation changed")
    frame = pd.read_parquet(data / "validation.parquet")
    rows = [dict(assay_id=gb1.ASSAY, amino_acids=s) for s in frame.amino_acids]
    results = {}
    for mode in ["single", "ensemble"]:
        bundle = root / mode
        manifest = read_json(bundle / "report.json")
        expected = []
        for member in manifest["members"]:
            folder = "confirmation" if member["seed"] == 47 else "screen"
            path = root / folder / f"{manifest['recipe']}_{member['seed']}_validation.npz"
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["record_id"], frame.record_id):
                    raise ValueError("reference prediction alignment changed")
                expected.append(saved["prediction"])
        actual = []
        for offset in range(0, len(rows), 4096):
            actual.extend(r["prediction"] for r in native.predict(bundle, rows[offset:offset+4096]))
        error = float(abs(np.mean(expected, axis=0) - np.array(actual)).max())
        if error > 1e-5:
            raise ValueError(f"original CPU/GPU prediction replay failed: {error}")
        with tempfile.TemporaryDirectory(prefix="minimol_gb1_isolated_") as folder:
            temp = Path(folder)
            shutil.copytree(bundle, temp / "bundle")
            (temp / "records.json").write_text(json.dumps(rows[:256]))
            (temp / "probe.py").write_text(PROBE)
            env = os.environ.copy()
            env.update(PYTHONPATH=str(WORKSPACE / "src"), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
            proc = subprocess.run([str(WORKSPACE / ".venv/bin/python"), str(temp / "probe.py"),
                                   str(temp / "bundle"), str(temp / "records.json"), str(WORKSPACE)],
                                  cwd=temp, capture_output=True, text=True, env=env, timeout=60)
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            result = json.loads(proc.stdout)
        result.update(original_gpu_prediction_max_abs_error=error, parameters=manifest["parameters"],
                      bundle_report_sha256=sha256_file(bundle / "report.json"),
                      payload_bytes=sum(p.stat().st_size for p in bundle.iterdir()))
        results[mode] = result
    result = dict(status="PASS", bundles=results, validation_rows=len(frame), test_labels_read=False,
                  runtime_dependencies_in_payload=False, checker_sha256=sha256_file(__file__))
    write_json(cache_destination(args.out, "artifacts"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
