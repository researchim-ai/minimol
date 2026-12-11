"""Consumed-development error/ranking audit and TRAIN composition; no threshold fitting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from train_gene_warmup_v1 import metrics

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def error_summary(probabilities, labels, codes, offsets):
    result = metrics(probabilities, labels, codes, offsets)
    all_y, all_p = [], []
    for i, offset in enumerate(offsets):
        mask = np.array(codes[i, offset : offset + 16384] < 4)
        mask[:256], mask[-256:] = False, False
        all_y.append(labels[i, :, offset : offset + 16384][:, mask])
        all_p.append(probabilities[i][:, mask])
    y = np.concatenate(all_y, axis=1).astype(bool)
    p = np.concatenate(all_p, axis=1).astype(np.float64)
    tp, fp, fn, tn = np.asarray(result["counts"]).T
    result.update(
        prevalence=float(y.mean()),
        predicted_positive_fraction=float((p >= 0.5).mean()),
        precision_by_strand=(tp / np.maximum(1, tp + fp)).tolist(),
        recall_by_strand=(tp / np.maximum(1, tp + fn)).tolist(),
        false_positive_rate_by_strand=(fp / np.maximum(1, fp + tn)).tolist(),
        mean_score_if_positive=float(p[y].mean()),
        mean_score_if_negative=float(p[~y].mean()),
        auroc_macro=float(np.mean([roc_auc_score(a, b) for a, b in zip(y, p, strict=True)])),
        auprc_macro=float(
            np.mean([average_precision_score(a, b) for a, b in zip(y, p, strict=True)])
        ),
        binary_log_loss=float(
            log_loss(y.ravel(), np.clip(p.ravel(), 1e-7, 1 - 1e-7), labels=[0, 1])
        ),
    )
    scan = []
    for threshold in np.linspace(0.05, 0.95, 19):
        b = p >= threshold
        a = (y & b).sum(1)
        den = 2 * a + (~y & b).sum(1) + (y & ~b).sum(1)
        scan.append(
            dict(threshold=float(threshold), macro_f1=float(np.mean(2 * a / np.maximum(1, den))))
        )
    result["diagnostic_threshold_grid"] = scan
    result["diagnostic_best_grid_f1"] = max(scan, key=lambda x: x["macro_f1"])
    result["threshold_grid_scope"] = (
        "post-hoc consumed-development diagnostic only; not validated, not adopted for inference"
    )
    bins = []
    for index in range(10):
        keep = (p >= index / 10) & (p < (index + 1) / 10) if index < 9 else p >= 0.9
        if keep.any():
            bins.append(
                dict(
                    lower=index / 10,
                    upper=(index + 1) / 10,
                    count=int(keep.sum()),
                    mean_prediction=float(p[keep].mean()),
                    observed_positive=float(y[keep].mean()),
                )
            )
    result["calibration_bins"] = bins
    return result


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tr = Path("artifacts/gene_expansion_v4/data2")
    rows = json.loads((tr / "train_rows.json").read_text())
    codes = np.load(tr / "train_codes.npy", mmap_mode="r")
    labels = np.load(tr / "train_labels.npy", mmap_mode="r")
    groups = defaultdict(lambda: dict(rows=0, known_bases=0, cds_strand_bases=0, gc=0))
    for i, row in enumerate(rows):
        g = groups[row["taxaonomy"][-1]]
        g["taxonomy"] = row["taxaonomy"]
        c, y = codes[i, 40960:57344], labels[i, :, 40960:57344]
        keep = c < 4
        g["rows"] += 1
        g["known_bases"] += int(keep.sum())
        g["cds_strand_bases"] += int(y[:, keep].sum())
        g["gc"] += int(((c == 1) | (c == 2)).sum())
    for g in groups.values():
        g["central_crop_cds_prevalence"] = g["cds_strand_bases"] / (2 * g["known_bases"])
        g["central_crop_gc_fraction"] = g["gc"] / g["known_bases"]
    results = {}
    for genus, path in [
        ("coccidioides", "artifacts/gene_warmup_v1/data"),
        ("mycena", "artifacts/mycena_development_v1/data"),
    ]:
        path = Path(path)
        c = np.load(path / "validation_codes.npy", mmap_mode="r")
        y = np.load(path / "validation_labels.npy", mmap_mode="r")
        offsets = json.loads((path / "validation_offsets.json").read_text())
        for variant in ["best", "last"]:
            file = Path("artifacts/gene_multicohort_v5") / f"{variant}_{genus}.npz"
            values = np.load(file, allow_pickle=False)["probabilities"]
            results[f"{genus}_{variant}"] = dict(
                **error_summary(values, y, c, offsets), predictions_sha256=sha(file)
            )
    write(
        out / "report.json",
        dict(
            status="COMPLETE_ERROR_RANKING_AND_TRAIN_COMPOSITION_AUDIT",
            train_groups=dict(groups),
            errors=results,
            source_data_report_sha256=sha(tr / "report.json"),
            runner_sha256=sha(__file__),
            fits=0,
            thresholds_adopted=False,
            independent_test=False,
            reserved_assessment_opened=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/gene_diagnosis_v6/error_audit")
    run(parser.parse_args().out)
