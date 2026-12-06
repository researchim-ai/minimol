"""CPU/GPU0 and relocated generic direct-target ADMET checks, without test Y."""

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

from minimol import admet_continuous_inference as native
from minimol import research_admet_continuous as reg
from minimol.hub.core import WORKSPACE, cache_destination, write_json


def verify(pilot, protocol, out, device):
    out = cache_destination(out, "artifacts")
    reg.setup(device)
    base = reg.artifact(pilot)
    _, data, source = reg.protocol(protocol)
    frame = pd.read_csv(data / "validation.csv").head(256)
    records = [dict(smiles=value) for value in frame.Drug]
    test_inputs = pd.read_csv(data / "test_inputs.csv", keep_default_na=False)
    invalid = test_inputs.iloc[source["invalid_test_rows"]].Drug.tolist() or ["invalid-smiles"]
    records.extend(dict(smiles=value) for value in invalid)
    x, _ = reg.features(frame.Drug.tolist())
    errors = []
    for seed in reg.SEEDS:
        _, report, model = reg.load(base / f"seed{seed}_agent_run/model")
        nx = reg.normalize(x, report["state"])
        with torch.no_grad():
            cpu = reg.decode(model(torch.from_numpy(nx)).numpy(), report["state"])
            gpu = reg.decode(model.to(device)(torch.from_numpy(nx).to(device)).cpu().numpy(), report["state"])
        errors.append(float(np.max(np.abs(cpu - gpu))))
    if max(errors) > 1e-5:
        raise ValueError("CPU/device parity failed")
    names = ["single", "ensemble", "ridge", "extra_trees"]
    expected = {name: native.predict(base / f"bundle_{name}_agent_run/bundle", records) for name in names}
    with tempfile.TemporaryDirectory(prefix="minimol-lipo-inference-") as temporary:
        temporary = Path(temporary)
        for name in names:
            shutil.copytree(base / f"bundle_{name}_agent_run/bundle", temporary / name)
        real_open, real_io = builtins.open, io.open

        def guarded_opener(original):
            def guarded(file, *args, **kwargs):
                if isinstance(file, (str, Path)):
                    path = Path(file).resolve()
                    if any(path.is_relative_to(WORKSPACE / area) for area in ["data", "artifacts"]):
                        raise AssertionError("serving attempted original cache read")
                return original(file, *args, **kwargs)
            return guarded

        try:
            builtins.open, io.open = guarded_opener(real_open), guarded_opener(real_io)
            actual = {name: native.predict(temporary / name, records) for name in names}
        finally:
            builtins.open, io.open = real_open, real_io
    native_errors = {name: max(abs(a["value"] - b["value"]) for a, b in
                               zip(expected[name], actual[name], strict=True)) for name in names}
    if max(native_errors.values()) != 0:
        raise ValueError("relocated serving differs")
    if any(values[-1]["fallback"] != "fixed_train_median" for values in actual.values()):
        raise ValueError("invalid input fallback failed")
    result = dict(status="PASS", device=device, validation_records=len(frame), invalid_records=len(invalid),
                  cpu_device_max_absolute_errors=errors, tolerance=1e-5,
                  relocated_bundle_max_errors=native_errors, original_cache_reads_denied=True,
                  test_labels_read=False, reference_molecules_or_labels_in_bundles=False,
                  bundle_bytes={name: sum(p.stat().st_size for p in (base / f"bundle_{name}_agent_run/bundle").iterdir()) for name in names})
    write_json(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(verify(args.pilot, args.protocol, args.out, args.device), indent=2))


if __name__ == "__main__":
    main()
