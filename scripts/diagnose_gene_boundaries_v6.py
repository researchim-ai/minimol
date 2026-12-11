"""Locate errors around binary-CDS switches; not gene/splice boundary accuracy."""

import json
from pathlib import Path

import numpy as np

from minimol.carbon_training_data import write


def boundary_band(labels, radius=128):
    switches = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    delta = np.zeros(len(labels) + 1, np.int32)
    np.add.at(delta, np.maximum(0, switches - radius), 1)
    np.add.at(delta, np.minimum(len(labels), switches + radius), -1)
    return np.cumsum(delta[:-1]) > 0


def run():
    result = {}
    for genus, path in [
        ("coccidioides", "artifacts/gene_warmup_v1/data"),
        ("mycena", "artifacts/mycena_development_v1/data"),
    ]:
        root = Path(path)
        y = np.load(root / "validation_labels.npy", mmap_mode="r")
        c = np.load(root / "validation_codes.npy", mmap_mode="r")
        offsets = json.loads((root / "validation_offsets.json").read_text())
        for variant in ["best", "last"]:
            p = np.load(f"artifacts/gene_multicohort_v5/{variant}_{genus}.npz")["probabilities"]
            counts = {
                name: dict(known=0, tp=0, fp=0, fn=0, tn=0)
                for name in ["within128bp_of_binary_cds_switch", "farther_than128bp"]
            }
            for i, offset in enumerate(offsets):
                mask = np.array(c[i, offset : offset + 16384] < 4)
                mask[:256], mask[-256:] = False, False
                for strand in range(2):
                    truth = y[i, strand, offset : offset + 16384].astype(bool)
                    prediction = p[i, strand] >= 0.5
                    near = boundary_band(y[i, strand])[offset : offset + 16384]
                    for name, within in zip(counts, [near, ~near], strict=True):
                        keep = mask & within
                        a, b = truth[keep], prediction[keep]
                        d = counts[name]
                        d["known"] += int(keep.sum())
                        for k, v in [
                            ("tp", a & b),
                            ("fp", ~a & b),
                            ("fn", a & ~b),
                            ("tn", ~a & ~b),
                        ]:
                            d[k] += int(v.sum())
            result[f"{genus}_{variant}"] = counts
    write(
        "artifacts/gene_diagnosis_v6/boundary_audit.json",
        dict(
            status="COMPLETE_BINARY_CDS_SWITCH_BAND_DIAGNOSTIC",
            results=result,
            radius_bp=128,
            threshold=0.5,
            independent_test=False,
            scope="Bands around union-mask changes, not actual gene/start-stop/splice labels; reference-derived error diagnosis only",
        ),
    )


if __name__ == "__main__":
    run()
