"""Independently replay cached development metrics and verify frozen run identities."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def verify(config, run, out):
    p = json.loads(Path(config).read_text())
    run = Path(run)
    r = json.loads((run / "report.json").read_text())
    if r["config_sha256"] != sha(config) or r["model_sha256"] != sha(run / "best.pt"):
        raise ValueError("run/config/checkpoint identity mismatch")
    for path, digest in p["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("executed code changed")
    data = Path(p["data"])
    if sha(data / "report.json") != p["data_report_sha256"]:
        raise ValueError("data report identity mismatch")
    dr = json.loads((data / "report.json").read_text())
    validation = Path(dr["validation_data"])
    if sha(validation / "report.json") != dr["validation_report_sha256"]:
        raise ValueError("validation identity mismatch")
    vr = json.loads((validation / "report.json").read_text())
    for root, receipt in [(data, dr), (validation, vr)]:
        for name, digest in receipt["files"].items():
            if sha(root / name) != digest:
                raise ValueError("array/metadata identity mismatch")
    c = np.load(validation / "validation_codes.npy", mmap_mode="r")
    y = np.load(validation / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((validation / "validation_offsets.json").read_text())
    masks, targets = [], []
    for i, offset in enumerate(offsets):
        mask = np.array(c[i, offset : offset + 16384] < 4)
        mask[:256], mask[-256:] = False, False
        masks.append(mask)
        targets.append(y[i, :, offset : offset + 16384])
    mask = np.stack(masks)
    targets = np.stack(targets)
    checks = {}
    for name, prediction_file, expected in [
        ("primary_16kb", "validation_predictions.npz", r["validation"]),
        ("secondary_32kb", "validation_32k_predictions.npz", r["validation_32k"]),
        ("parent_32kb", "parent_32k_predictions.npz", r["parent_32k"]),
    ]:
        pred = np.load(run / prediction_file, allow_pickle=False)["probabilities"]
        if (
            pred.shape != targets.shape
            or not np.isfinite(pred).all()
            or np.any((pred < 0) | (pred > 1))
        ):
            raise ValueError("invalid cached predictions")
        f1, brier = [], []
        for strand in range(2):
            truth, probability = targets[:, strand][mask], pred[:, strand][mask].astype(np.float64)
            f1.append(f1_score(truth, probability >= 0.5, zero_division=0))
            brier.append(brier_score_loss(truth, probability))
        actual = dict(macro_f1=float(np.mean(f1)), macro_brier=float(np.mean(brier)))
        if any(abs(actual[key] - expected[key]) > 1e-12 for key in actual):
            raise ValueError("independent sklearn metric replay differs")
        checks[name] = dict(**actual, predictions_sha256=sha(run / prediction_file))
    release = Path("artifacts/release_candidate_v2/minimol-local-release-v2.tar.gz")
    if sha(release) != "950020447c79e2ef84da692006b95bd5d4c82df3aaeab18c38970975451f76cb":
        raise ValueError("frozen release changed")
    write(
        out,
        dict(
            status="PASS_HASHES_AND_INDEPENDENT_CACHED_METRICS",
            checks=checks,
            release_v2_unchanged=True,
            independent_test=False,
            report_sha256=sha(run / "report.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    verify(args.config, args.run, args.out)
