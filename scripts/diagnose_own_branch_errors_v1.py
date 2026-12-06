#!/usr/bin/env python3
"""CPU-only validation attribution from preserved own prediction caches."""

import json
import time
from pathlib import Path

import numpy as np

from minimol.evaluation.reg_own_branch_errors import describe
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def main():
    root = Path("artifacts/reg_own_branch_errors_v1")
    if root.exists():
        raise ValueError("preserve completed diagnosis")
    tick = time.monotonic()
    paths = dict(
        construct="artifacts/reg_construct_rc_pair_v1/rc_consistency/validation_predictions.npz",
        expanded="artifacts/reg_readout_probe_v1/validation_predictions.npz",
        standard="artifacts/reg_dual_full_v1/validation_own.npz",
        reference="artifacts/reg_own_ensemble_benchmark_v1/validation_malinois.npz",
    )
    ar = Path("data/processed/malinois_full_author_v1/validation")
    arrays = {k: np.load(ar / (k + ".npy")) for k in ["y", "sequence_hash", "locus_group", "lengths"]}
    loaded = {}
    for name, path in paths.items():
        with np.load(path) as d:
            for key in ["y", "locus_group"]:
                if not np.array_equal(d[key], arrays[key]):
                    raise ValueError("cache alignment failed: " + name + "/" + key)
            if "sequence_hash" in d and not np.array_equal(d["sequence_hash"], arrays["sequence_hash"]):
                raise ValueError("sequence identity mismatch")
            loaded[name] = d["summary" if name == "expanded" else "mu"].astype(float)
    result = describe(loaded["construct"], loaded["expanded"], arrays["y"], arrays["lengths"], loaded["reference"])
    delta = np.abs((loaded["construct"] + loaded["expanded"])*0.5-loaded["standard"])
    # Component caches were evaluated with different backend settings. Disclose
    # the difference; never silently treat reconstructed values as exact export.
    if delta.mean() > 0.001 or delta.max() > 0.01:
        raise ValueError("cached composition incompatible with preserved standard")
    result.update(
        status="COMPLETED_DIAGNOSTIC_ONLY", test_opened=False, model_trained=False,
        expanded_cache_identity="labels+locus ordering+composition consistency; historical cache lacks sequence_hash",
        cached_mean_vs_preserved_standard_mean_abs_delta=float(delta.mean()),
        cached_mean_vs_preserved_standard_max_abs_delta=float(delta.max()),
        timing_seconds=time.monotonic()-tick,
        input_hashes={p: sha256_file(p) for p in [
            __file__, "src/minimol/evaluation/reg_own_branch_errors.py",
            "tests/unit/test_reg_own_branch_errors.py", *paths.values(),
            *[str(ar/(k+".npy")) for k in arrays],
        ]},
    )
    root.mkdir()
    atomic_json(root / "report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
