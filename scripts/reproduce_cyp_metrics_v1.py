"""Recompute every released CYP metric/interval from checksummed public benchmark evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.cyp_inference import ENDPOINTS
from minimol.research_cyp_eval import score


def verify(asset):
    root = Path(asset).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if m["schema"] != "minimol_cyp_reproduction_data_v1" or m["endpoints"] != ENDPOINTS:
        raise ValueError("reviewed public benchmark data required")
    for name, digest in m["files"].items():
        rel = Path(name)
        path = (root / rel).resolve()
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not path.is_relative_to(root)
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("benchmark checksum/path mismatch")
    report = json.loads((root / "benchmark/assessment.json").read_text())
    result = {}
    for endpoint in ENDPOINTS:
        folder = root / "benchmark" / endpoint
        frame = pd.read_parquet(folder / "inputs.parquet")
        labels = pd.read_parquet(folder / "labels.parquet")
        if not np.array_equal(frame.record_id, labels.record_id):
            raise ValueError("label alignment mismatch")
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            if not np.array_equal(z["record_id"], frame.record_id.to_numpy(str)):
                raise ValueError("prediction alignment mismatch")
            values = {k: z[k].copy() for k in z.files if k != "record_id"}
        expected = report["results"][endpoint]
        actual = score(
            frame,
            values,
            labels.value.to_numpy(float),
            expected["primary"],
            expected["selected_control"],
        )
        if actual != expected:
            raise ValueError("released metrics/intervals mismatch")
        result[endpoint] = dict(
            primary=actual["primary"],
            value=actual["metrics"]["ensemble"][actual["primary"]],
            adjusted_primary_gain_supported=actual["adjusted_primary_gain_supported"],
        )
    return dict(
        status="PASS_ALL_SIX_PUBLIC_METRIC_AND_INTERVAL_REPLAYS",
        endpoints=result,
        new_model_fits=0,
        new_independent_quality_evaluation=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset")
    a = p.parse_args(argv)
    print(json.dumps(verify(a.asset), indent=2))


if __name__ == "__main__":
    main()
