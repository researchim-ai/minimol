"""Fixed TRAIN-only7mer control on the exact same fungal development split."""

import argparse
import json
from pathlib import Path

import numpy as np
from train_gene_warmup_v1 import metrics

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.research_cds_reference import baseline_probabilities, kmer


def run(data, out):
    data, out = Path(data), Path(out)
    r = json.loads((data / "report.json").read_text())
    for name, digest in r["files"].items():
        if sha(data / name) != digest:
            raise ValueError("data changed")
    out.mkdir(parents=True, exist_ok=False)
    x = np.load(data / "train_codes.npy", mmap_mode="r")
    y = np.load(data / "train_labels.npy", mmap_mode="r")
    counts = np.zeros(4**7, np.float64)
    positive = np.zeros((2, 4**7), np.float64)
    for i in range(0, len(x), 8):
        ids, valid = kmer(x[i : i + 8])
        keys = ids[valid]
        counts += np.bincount(keys, minlength=4**7)
        for strand in range(2):
            positive[strand] += np.bincount(
                keys, weights=y[i : i + 8, strand, 3:-3][valid], minlength=4**7
            )
    prior = np.array(r["train_prior"])
    table = (positive + 20 * prior[:, None]) / (counts[None, :] + 20)
    vx = np.load(data / "validation_codes.npy", mmap_mode="r")
    vy = np.load(data / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((data / "validation_offsets.json").read_text())
    values = []
    for i, offset in enumerate(offsets):
        values.append(
            baseline_probabilities(table, prior, vx[i : i + 1])[0, :, offset : offset + 16384]
        )
    values = np.asarray(values)
    np.savez_compressed(out / "model.npz", table=table, prior=prior)
    np.savez_compressed(out / "predictions.npz", probabilities=values)
    write(
        out / "report.json",
        dict(
            status="COMPLETE_MATCHED_TRAIN_ONLY_7MER_CONTROL",
            parameters=32770,
            scores=metrics(values, vy, vx, offsets),
            data_report_sha256=sha(data / "report.json"),
            model_sha256=sha(out / "model.npz"),
            runner_sha256=sha(__file__),
            prediction_sha256=sha(out / "predictions.npz"),
            selection="fixed7mer,prior_strength20;no validation tuning",
            independent_test=False,
            scope="same sourceTRAIN records; all known7mer centers used for fit",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.data, a.out)
