"""Replay frozen transfer predictions and cached metrics with target decoders blocked."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from minimol import research_mrna_context as original
from minimol import research_mrna_transfer as transfer


def verify(config, predictions, assessment, out):
    c = transfer.protocol(config)
    predictions, assessment, out = map(Path, [predictions, assessment, out])
    original.checked_run(predictions)
    result = original.checked_run(assessment)
    if result["prediction_report_sha256"] != transfer.portable.sha(predictions / "report.json"):
        raise ValueError("assessment/prediction binding changed")
    if result["protocol_sha256"] != transfer.portable.sha(config):
        raise ValueError("assessment/protocol binding changed")
    out.mkdir(parents=True, exist_ok=False)
    projected_reads = []
    reader = pd.read_parquet

    def input_only(path, *args, **kwargs):
        name = Path(path).resolve()
        if name == (transfer.ROOT / c["source"]).resolve():
            if kwargs.get("columns") != ["transcript_id", "sequence", "cds"]:
                raise ValueError("target source decoder must project input columns only")
            projected_reads.append(kwargs["columns"])
        elif name.name != "inputs.parquet":
            raise ValueError("unexpected Parquet decoder access")
        return reader(path, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise ValueError("fresh target decoding or label-loader access forbidden during replay")

    with (
        patch.object(pd, "read_parquet", input_only),
        patch.object(transfer.sealed, "float32_bits", forbidden),
        patch.object(original, "labels", forbidden),
    ):
        transfer.predict(config, out / "prediction_replay")
        with (
            np.load(predictions / "predictions.npz", allow_pickle=False) as a,
            np.load(out / "prediction_replay/predictions.npz", allow_pickle=False) as b,
        ):
            errors = {k: float(np.max(np.abs(a[k] - b[k]))) for k in transfer.METHODS}
            if any(errors.values()):
                raise ValueError("fresh native transfer predictions changed")
            with (
                np.load(assessment / "labels.npz", allow_pickle=False) as labels,
                np.load(predictions / "cohort.npz", allow_pickle=False) as cohort,
            ):
                replay = transfer.metrics(
                    labels["target"], {k: a[k] for k in a.files}, cohort["groups"]
                )
        if any(result[k] != value for k, value in replay.items()):
            raise ValueError("cached descriptive metrics changed")
    report = dict(
        status="PASS_ALL_SEVEN_PREDICTIONS_AND_CACHED_METRICS_EXACT",
        fresh_prediction_max_abs_errors=errors,
        target_source_input_projections=projected_reads,
        fresh_target_decoding_blocked=True,
        cached_labels_only_for_metric_replay=True,
        new_fits=0,
        protocol_sha256=transfer.portable.sha(config),
        prediction_report_sha256=transfer.portable.sha(predictions / "report.json"),
        assessment_report_sha256=transfer.portable.sha(assessment / "report.json"),
    )
    original.write(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/research/mrna_transfer_v1.json")
    p.add_argument("--predictions", default="artifacts/mrna_transfer_v1/predictions")
    p.add_argument("--assessment", default="artifacts/mrna_transfer_v1/assessment")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.config, a.predictions, a.assessment, a.out), indent=2))


if __name__ == "__main__":
    main()
