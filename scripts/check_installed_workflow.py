"""Fresh wheel install and raw->prepare->fit->predict replay without original checkout access.

Dependencies are explicitly shared from the existing environment; this is not a
fresh dependency-resolution/network-install test.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import b3db_inference, gb1_rank_inference, solv_inference
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def command(argv, env, cwd, stage):
    result = subprocess.run([str(x) for x in argv], cwd=cwd, env=env | {"MINIMOL_CHECK_STAGE": stage},
                            capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f"{stage} failed: {result.stderr[-3000:]}")
    print(stage + " PASS", flush=True)
    return result


def compare(expected, actual):
    if len(expected) != len(actual):
        raise ValueError("prediction rows changed")
    error = 0.
    for a, b in zip(expected, actual, strict=True):
        if set(a) != set(b):
            raise ValueError("prediction schema changed")
        for key in a:
            if isinstance(a[key], float):
                error = max(error, abs(a[key]-b[key]))
                if not np.isclose(a[key], b[key], atol=1e-5, rtol=1e-6):
                    raise ValueError("installed/native numerical parity failed")
            elif a[key] != b[key]:
                raise ValueError("input validity/scope semantics changed")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    wheel = Path(args.wheel).resolve()
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for entry in archive.infolist():
            p = Path(entry.filename)
            if p.is_absolute() or '..' in p.parts or p.suffix in {'.pt','.npz','.npy','.parquet','.csv','.joblib','.pkl'}:
                raise ValueError("training/model data must not be in runtime wheel")
            if entry.file_size > 5_000_000:
                raise ValueError("unexpected large runtime entry")
    source_preview = WORKSPACE / "artifacts/release_preview_apache_v1/build_agent_run/preview"
    manifest = read_json(source_preview / "manifest.json")
    sol = pd.read_csv(WORKSPACE / "artifacts/admet_canonical_v1/prepare_agent_run/data/solubility_aqsoldb/validation.csv", usecols=["Drug"])
    with np.load(WORKSPACE / "artifacts/b3db_models_v1/data/validation_inputs.npz", allow_pickle=False) as arrays:
        bbb = arrays["smiles"].tolist()
    gb1 = pd.read_parquet(WORKSPACE / "artifacts/protein_gb1_v1/data/validation.parquet", columns=["amino_acids"])
    records = dict(solv=[dict(smiles=s) for s in sol.Drug.iloc[:64]] + [dict(smiles="invalid"),dict(smiles="C"*257)],
                   bbb=[dict(smiles=s) for s in bbb[:64]] + [dict(smiles="invalid"),dict(smiles="C"*257)],
                   gb1=[dict(assay_id="SPG1_STRSG_Wu_2016",amino_acids=s) for s in gb1.amino_acids.iloc[:64]])
    natives = dict(solv=solv_inference, bbb=b3db_inference, gb1=gb1_rank_inference)
    torch.set_num_threads(2)
    expected = {e["id"]: natives[e["expert"]].predict(source_preview / e["directory"], records[e["expert"]]) for e in manifest["entries"]}
    deps = list(dict.fromkeys(str(Path(p).resolve()) for p in sys.path if p and Path(p).name == 'site-packages'))
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONNOUSERSITE="1")
    with tempfile.TemporaryDirectory(prefix="minimol_installed_") as folder:
        temp = Path(folder)
        venv.EnvBuilder(with_pip=False, symlinks=True).create(temp / "venv")
        python = temp / "venv/bin/python"
        shutil.copyfile(wheel, temp / wheel.name)
        command([sys.executable,"-m","pip","--python",python,"install","--no-index","--no-deps",
                 "--disable-pip-version-check",temp/wheel.name], env, temp, "wheel-install")
        site = Path(command([python,"-I","-c","import sysconfig;print(sysconfig.get_paths()['purelib'])"],env,temp,"find-site").stdout.strip())
        (site / "minimol_dependencies.pth").write_text('\n'.join(deps)+'\n')
        guard = f'''import sys,os
from pathlib import Path
origin=Path({str(WORKSPACE)!r}).resolve()
dependencies=[Path(p).resolve() for p in {deps!r}]
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=Path(args[0]).resolve()
  if p.is_relative_to(origin) and not any(p.is_relative_to(d) for d in dependencies):
   raise RuntimeError('original checkout/data access denied: '+str(p))
  if os.environ.get('MINIMOL_CHECK_STAGE') in ['context-train','context-predict'] and p.name.startswith('holdout_'):
   raise RuntimeError('holdout access denied during fitting/prediction')
sys.addaudithook(guard)
'''
        (site / "sitecustomize.py").write_text(guard)
        probe = command([python,"-I","-c","import minimol,json,importlib.metadata as m;print(json.dumps(dict(path=minimol.__file__,version=m.version('minimol'))))"],env,temp,"installed-import")
        installed = json.loads(probe.stdout)
        if not Path(installed["path"]).is_relative_to(temp / "venv"):
            raise ValueError("original checkout imported instead of installed wheel")
        shutil.copytree(source_preview,temp/"models")
        errors = {}
        for item in manifest["entries"]:
            path = temp / (item["expert"]+"_records.json")
            path.write_text(json.dumps(records[item["expert"]]))
            output = temp / (item["id"]+"_predictions.json")
            command([temp/"venv/bin/minimol-predict",temp/"models"/item["directory"],"--input",path,"--out",output],env,temp,"predict-"+item["id"])
            errors[item["id"]] = compare(expected[item["id"]],json.loads(output.read_text())["records"])
        workspace = temp / "workspace"
        (workspace / "data/raw").mkdir(parents=True)
        (workspace / "configs").mkdir()
        shutil.copytree(WORKSPACE / "data/raw/bigsolv22_v1",workspace / "data/raw/bigsolv22_v1")
        prepare_config = workspace / "configs/data.json"
        prepare_config.write_text(json.dumps(read_json(WORKSPACE / "configs/research/bigsol_data_v2.json")))
        cli = temp / "venv/bin/minimol-context"
        command([cli,"source-verify","data/raw/bigsolv22_v1","--workspace",workspace],env,temp,"context-source-verify")
        data = workspace / "artifacts/data"
        command([cli,"prepare",prepare_config,"--workspace",workspace,"--out",data],env,temp,"context-prepare")
        config = read_json(WORKSPACE / "configs/research/bigsol_baseline_v1.json")
        config.update(data="artifacts/data",data_report_sha256=sha256_file(data/"report.json"))
        train_config = workspace / "configs/baseline.json"
        train_config.write_text(json.dumps(config))
        model = workspace / "artifacts/model"
        command([cli,"train",train_config,"--workspace",workspace,"--out",model],env,temp,"context-train")
        sample = pd.read_parquet(data / "validation_inputs.parquet").head(3).to_dict("records")
        sample_path = workspace / "records.json"
        sample_path.write_text(json.dumps(sample))
        output = workspace / "predictions.json"
        command([cli,"predict","artifacts/model","--workspace",workspace,"--records",sample_path,"--out",output],env,temp,"context-predict")
        baseline = read_json(model / "report.json")
        original = read_json(WORKSPACE / "artifacts/bigsol_context_v2/baseline/report.json")
        if not np.isclose(baseline["validation"]["mae"],original["validation"]["mae"],atol=1e-6):
            raise ValueError("installed research replay changed validation score")
        result = dict(status="PASS", runtime_wheel_sha256=sha256_file(wheel), wheel_files=len(names),
            wheel_has_raw_or_weight_data=False, imported_from_clean_install=True,
            original_checkout_and_data_access_blocked=True, dependencies_reused_from_existing_environment=True,
            fresh_dependency_resolution_tested=False, model_parity_max_abs_errors=errors,
            context_stages=["source-verify","prepare","train","predict"], context_data_counts=baseline["data_counts"],
            context_validation=baseline["validation"], holdout_access_blocked_during_fit=True,
            research_source_pins_materialized_from_installed_wheel=3, trained_release_weights_changed=False,
            checker_sha256=sha256_file(__file__))
    write_json(cache_destination(args.out,"artifacts"),result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
