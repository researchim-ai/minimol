"""Recompute continuation validation,retain every seed and verify CPU weight replay."""

import argparse

import numpy as np
import torch

from minimol import research_rna_castillo_fast as fast
from minimol import research_rna_castillo_models as models
from minimol import research_rna_castillo_train as train
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_continue import protocol
from minimol.research_rna_castillo_data import load
from minimol.research_rna_castillo_train_verify import artifact
from minimol.tracking import sha256_file


def files(root, report):
    for name, digest in report["files"].items():
        if "/" in name or name.startswith(".") or sha256_file(root / name) != digest:
            raise ValueError("model artifact changed")


def verify(config, out):
    c = read_json(config)
    if c["schema"] != "minimol_rna_castillo_continuation_verification_v1":
        raise ValueError("fixed continuation verification required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("verification dependency changed")
    continuation, p = protocol(WORKSPACE / c["protocol"])
    base = read_json(WORKSPACE / c["original_verification"])
    if base["status"] != "PASS_FRESH_SIX_FITS_CPU_REPLAY" or len(c["runs"]) != 3:
        raise ValueError("original six fits and three new fits required")
    _, parts = load(p["data"], ("train", "validation"))
    tr, val = parts["train"], parts["validation"]
    state = dict(
        mean=float(tr.value.mean()),
        scale=max(float(tr.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    steps = 90 * sum(
        (int(tr.sequence.str.len().eq(length).sum()) + p["batch"] - 1) // p["batch"]
        for length in [25, 50]
    )
    ids = np.concatenate([np.flatnonzero(val.cohort.eq(cohort))[:16] for cohort in ["n25", "n50"]])
    x, lengths = train.arrays(val.iloc[ids].reset_index(drop=True), "cpu")
    models.setup("cpu")
    rows = []
    predictions = {}
    seen = set()
    for path in c["runs"]:
        root = artifact(path)
        r = read_json(root / "report.json")
        seed = r["seed"]
        if (
            r["schema"] != "minimol_rna_castillo_continued_model_v1"
            or r["status"] != "COMPLETED_CONTINUATION"
            or r["family"] != "gated37k"
            or seed not in [11, 29, 47]
            or seed in seen
        ):
            raise ValueError("complete fixed new-only continuation required")
        seen.add(seed)
        files(root, r)
        if (
            r["protocol_sha256"] != sha256_file(WORKSPACE / c["protocol"])
            or r["completed_epochs"] != 90
            or r["optimizer_steps"] != steps
        ):
            raise ValueError("90 complete epochs and unchanged protocol required")
        if (
            r["future_test_labels_read"]
            or r["transfer_data_used"]
            or r["old_sample2019_weights_or_data_imported"]
        ):
            raise ValueError("fresh-only scope changed")
        parent = artifact(continuation["parents"][str(seed)])
        pr = read_json(parent / "report.json")
        if (
            r["parent"] != str(parent.relative_to(WORKSPACE))
            or r["parent_report_sha256"] != sha256_file(parent / "report.json")
            or r["history"][:30] != pr["history"]
        ):
            raise ValueError("fresh30epoch ancestry changed")
        if [h["epoch"] for h in r["history"]] != list(range(1, 91)) or read_json(
            root / "normalization.json"
        ) != state:
            raise ValueError("history or TRAIN normalization changed")
        best = min(r["history"], key=lambda h: h["mae"])
        with np.load(root / "validation_predictions.npz", allow_pickle=False) as data:
            if not np.array_equal(data["record_id"], val.record_id.to_numpy(str)):
                raise ValueError("validation alignment changed")
            pred = data["prediction"].copy()
        score = train.scores(val, pred)
        if (
            r["best_epoch"] != best["epoch"]
            or score != r["validation"]
            or score != {k: v for k, v in best.items() if k != "epoch"}
        ):
            raise ValueError("validation-only selection or metrics mismatch")
        net = fast.build("gated37k", seed)
        net.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        error = float(np.max(np.abs(train.predictions(net, x, lengths, state) - pred[ids])))
        if error > 2e-5 or r["parameters"] != sum(t.numel() for t in net.parameters()):
            raise ValueError("CPU replay or parameter count mismatch")
        predictions[("gated37k", seed)] = pred
        rows.append(
            dict(
                seed=seed,
                family="gated37k",
                run=str(root.relative_to(WORKSPACE)),
                parameters=r["parameters"],
                best_epoch=r["best_epoch"],
                validation=score,
                additional_fit_seconds=r["additional_fit_seconds"],
                model_sha256=r["files"]["model.pt"],
                report_sha256=sha256_file(root / "report.json"),
                cpu_replay_max_absolute_error=error,
            )
        )
    for row in base["models"]:
        if row["family"] != "reference475k":
            continue
        root = artifact(row["run"])
        if sha256_file(root / "report.json") != row["report_sha256"]:
            raise ValueError("original reference report changed")
        report = read_json(root / "report.json")
        files(root, report)
        with np.load(root / "validation_predictions.npz", allow_pickle=False) as data:
            if not np.array_equal(data["record_id"], val.record_id.to_numpy(str)):
                raise ValueError("reference alignment changed")
            predictions[("reference475k", row["seed"])] = data["prediction"].copy()
    scores = {
        family: train.scores(val, np.mean([predictions[(family, s)] for s in [11, 29, 47]], axis=0))
        for family in ["gated37k", "reference475k"]
    }
    gains = {
        cohort: 1
        - scores["gated37k"]["cohorts"][cohort]["mae"]
        / scores["reference475k"]["cohorts"][cohort]["mae"]
        for cohort in ["n25", "n50"]
    }
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "verification.json", c)
    result = dict(
        schema="minimol_rna_castillo_continuation_verified_series_v1",
        status="PASS_CONTINUATION_CPU_REPLAY",
        models=rows,
        validation_fixed_ensembles=scores,
        validation_relative_mae_gain=gains,
        overall_validation_relative_mae_gain=1
        - scores["gated37k"]["mae"] / scores["reference475k"]["mae"],
        comparison="own37153x3 at90epochs vs matched475k x3 at30epochs;both VAL-selected;unequal updates",
        future_test_labels_read=False,
        transfer_labels_read=False,
        quality_scope="development only;not a heldout or independent-lab win",
        additional_fit_seconds=sum(row["additional_fit_seconds"] for row in rows),
        automatic_publication=False,
        verifier_sha256=sha256_file(__file__),
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    verify(args.config, args.out)


if __name__ == "__main__":
    main()
