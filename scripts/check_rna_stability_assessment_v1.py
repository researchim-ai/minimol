"""Replay all frozen stability test predictions and cached grouped metrics, no new labels."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from minimol import research_rna_stability_assessment as assessment


def verify(config, predictions, results, out):
    c, _ = assessment.protocol(config)
    predictions, results, out = map(Path, [predictions, results, out])
    report = assessment.study.previous.checked_run(results)
    assessment.study.previous.checked_run(predictions)
    if report["prediction_report_sha256"] != assessment.study.portable.sha(
        predictions / "report.json"
    ):
        raise ValueError("assessment/prediction binding differs")
    if report["assessment_protocol_sha256"] != assessment.study.portable.sha(config):
        raise ValueError("assessment protocol differs")
    out.mkdir(parents=True, exist_ok=False)

    def forbidden(*args, **kwargs):
        raise ValueError("no fresh target float decoding during replay")

    with (
        patch.object(assessment.study, "labels", forbidden),
        patch.object(assessment.study.sealed, "select_float", forbidden),
        patch.object(assessment.study.sealed, "float32_bits", forbidden),
    ):
        assessment.predict(config, out / "prediction_replay")
        with (
            np.load(predictions / "predictions.npz", allow_pickle=False) as a,
            np.load(out / "prediction_replay/predictions.npz", allow_pickle=False) as b,
            np.load(predictions / "cohort.npz", allow_pickle=False) as cohort,
            np.load(results / "labels.npz", allow_pickle=False) as labels,
        ):
            errors = {k: float(np.max(np.abs(a[k] - b[k]))) for k in a.files}
            if any(errors.values()):
                raise ValueError("fresh prediction replay differs")
            state = json.loads((assessment.ROOT / c["training"] / "normalization.json").read_text())
            recomputed = assessment.score(
                labels["target"],
                {k: a[k] for k in a.files},
                cohort["tasks"],
                cohort["groups"],
                state["target_scale"],
            )
        if any(report[k] != value for k, value in recomputed.items()):
            raise ValueError("cached metric/bootstrap replay differs")
    result = dict(
        status="PASS_ALL_PREDICTIONS_METRICS_AND_GROUP_INTERVALS_EXACT",
        prediction_max_errors=errors,
        raw_target_decoder_blocked=True,
        cached_metric_replay=True,
        primary_quality_gate_pass=report["primary_quality_gate_pass"],
        assessment_report_sha256=assessment.study.portable.sha(results / "report.json"),
        assessment_protocol_sha256=assessment.study.portable.sha(config),
    )
    assessment.study.previous.write(out / "report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/research/rna_stability_assessment_v1.json")
    p.add_argument("--predictions", default="artifacts/rna_multitask_v1/test_predictions")
    p.add_argument("--assessment", default="artifacts/rna_multitask_v1/assessment")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.config, a.predictions, a.assessment, a.out), indent=2))


if __name__ == "__main__":
    main()
