"""GPU0 parity and relocated BBB serving with all original caches denied."""

import argparse
import builtins
import io
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minimol import bbb_inference as native
from minimol import research_bbb as bbb
from minimol.hub.core import WORKSPACE, cache_destination, write_json


def verify(out, device):
    out = cache_destination(out, "artifacts")
    bbb.setup(device)
    base = WORKSPACE / "artifacts/bbb_pilot_v1"
    frame = pd.read_csv(WORKSPACE / "artifacts/admet_canonical_v1/prepare_agent_run/data/bbb_martins/validation.csv")
    records = [dict(smiles=value) for value in frame.Drug]
    records.append(dict(smiles="invalid-smiles"))
    x, _ = bbb.features(frame.Drug.tolist())
    device_errors = []
    for seed in bbb.SEEDS:
        _, _, model = bbb.load(base / f"seed{seed}_agent_run/model")
        with torch.no_grad():
            cpu = model(torch.from_numpy(x)).sigmoid().numpy()
            accelerator = model.to(device)(torch.from_numpy(x).to(device)).sigmoid().cpu().numpy()
        device_errors.append(float(np.max(np.abs(cpu - accelerator))))
    if max(device_errors) > 1e-5:
        raise ValueError("CPU/device parity failed")
    expected = {}
    for name in ("single", "ensemble"):
        run = base / ("seed11_agent_run/model" if name == "single" else "ensemble_agent_run/ensemble")
        expected[name] = bbb.predict(run, records)
    # Copy only report + weights, then deny reads anywhere in original data/artifact caches.
    with tempfile.TemporaryDirectory(prefix="minimol-bbb-inference-") as temporary:
        temporary = Path(temporary)
        for name in expected:
            shutil.copytree(base / f"bundle_{name}_agent_run/bundle", temporary / name)
        real_open, real_io_open = builtins.open, io.open

        def guarded_opener(original):
            def guarded(file, *args, **kwargs):
                if isinstance(file, (str, bytes, Path)):
                    path = Path(file).resolve()
                    if any(path.is_relative_to((WORKSPACE / area).resolve()) for area in ("data", "artifacts")):
                        raise AssertionError("serving attempted original data/artifact cache read")
                return original(file, *args, **kwargs)
            return guarded

        try:
            builtins.open, io.open = guarded_opener(real_open), guarded_opener(real_io_open)
            actual = {name: native.predict(temporary / name, records) for name in expected}
        finally:
            builtins.open, io.open = real_open, real_io_open
    native_errors = {name: float(max(abs(a["probability"] - b["probability"])
                                    for a, b in zip(expected[name], actual[name], strict=True)))
                     for name in expected}
    if max(native_errors.values()) > 1e-7:
        raise ValueError("relocated serving parity failed")
    if any(not result[-1]["fallback"] == "fixed_train_prior" for result in actual.values()):
        raise ValueError("invalid input fallback failed")
    report = dict(status="PASS", device=device, validation_records=len(frame), invalid_records=1,
                  cpu_device_max_absolute_errors=device_errors, tolerance=1e-5,
                  relocated_single_ensemble_max_absolute_errors=native_errors,
                  all_original_data_and_artifact_caches_denied_during_relocated_serving=True,
                  test_labels_read=False,
                  bundle_bytes={name: sum(p.stat().st_size for p in
                                          (base / f"bundle_{name}_agent_run/bundle").iterdir()) for name in expected})
    write_json(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(verify(args.out, args.device), indent=2))


if __name__ == "__main__":
    main()
