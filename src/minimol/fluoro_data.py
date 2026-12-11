"""Measured GFP pilot inputs with exact reconstruction and a whole-protein transfer holdout."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import AA, feature

CONFIG = Path("configs/research/fluoro_transfer_v1.json")
SOURCE = Path("data/raw/protein_multitask_v1")


def reconstruct(reference, mutation):
    sequence = list(reference)
    positions = []
    for item in mutation.split(":"):
        match = re.fullmatch(r"([A-Z])([1-9][0-9]*)([A-Z])", item)
        if match is None:
            raise ValueError("canonical substitutions required")
        a, pos, b = match.groups()
        pos = int(pos) - 1
        if (
            a not in AA
            or b not in AA
            or a == b
            or not 0 <= pos < len(reference)
            or reference[pos] != a
            or pos in positions
        ):
            raise ValueError("mutation/reference mismatch or repeated site")
        positions.append(pos)
        sequence[pos] = b
    return "".join(sequence), tuple(sorted(positions))


def role(assay, positions):
    key = f"fluoro_v1:{assay}:{list(positions)}"
    return (
        "validation"
        if int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % 10 == 0
        else "train"
    )


def selected_table(paths, ids, columns):
    import pyarrow as pa

    tables = [
        pq.read_table(p, columns=columns, filters=[("DMS_id", "in", list(ids))]) for p in paths
    ]
    return pa.concat_tables(tables).to_pandas()


def prepare(out):
    c = json.loads(CONFIG.read_text())
    receipts = json.loads((SOURCE / "downloads.json").read_text())
    if receipts["protocol_sha256"] != sha(CONFIG):
        raise ValueError("protocol changed after source acquisition")
    paths = []
    for row in receipts["files"]:
        if sha(row["path"]) != row["sha256"]:
            raise ValueError("raw source changed")
        paths.append(row["path"])
    ids = list(c["assays"])
    frame = selected_table(paths, ids, ["DMS_id", "target_seq", "mutated_sequence", "mutant"])
    if set(frame.DMS_id) != set(ids):
        raise ValueError("all selected assays required")
    rows = []
    feature_arrays = []
    exact = {}
    for r in frame.itertuples():
        reference = c["assays"][r.DMS_id]["target_seq"]
        sequence, positions = reconstruct(reference, r.mutant)
        if reference != r.target_seq or sequence != r.mutated_sequence:
            raise ValueError("exact original reference/mutant reconstruction failed")
        assigned = "cold" if r.DMS_id == c["cold_assay"] else role(r.DMS_id, positions)
        previous = exact.setdefault(sequence, assigned)
        if previous != assigned:
            raise ValueError("identical full protein sequence across roles")
        rows.append(
            dict(
                assay=r.DMS_id,
                mutant=r.mutant,
                role=assigned,
                sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
            )
        )
        feature_arrays.append(feature(reference, sequence))
    for assay in ids:
        subset = frame[frame.DMS_id == assay]
        if (
            len(subset) != int(c["assays"][assay]["DMS_total_number_mutants"])
            or subset.mutant.duplicated().any()
        ):
            raise ValueError("publisher count or unique mutation QC failed")
    # Only training-protein numeric targets are requested here. Cold labels are not returned.
    labels = selected_table(paths, c["train_assays"], ["DMS_id", "mutant", "DMS_score"])
    target = {(r.DMS_id, r.mutant): float(r.DMS_score) for r in labels.itertuples()}
    if not np.isfinite(list(target.values())).all():
        raise ValueError("finite measured TRAIN-protein scores required")
    x = np.stack(feature_arrays)
    roles = np.array([r["role"] for r in rows])
    assay_index = np.array([ids.index(r["assay"]) for r in rows])
    y = np.zeros(len(rows), dtype=np.float32)
    raw_y = np.zeros(len(rows), dtype=np.float32)
    for assay in c["train_assays"]:
        train = np.array(
            [i for i, r in enumerate(rows) if r["assay"] == assay and r["role"] == "train"]
        )
        ordered = np.sort([target[(rows[i]["assay"], rows[i]["mutant"])] for i in train])
        indices = [i for i, r in enumerate(rows) if r["assay"] == assay]
        for i in indices:
            # Mid-CDF handles repeated brightness values; only TRAIN scores define the mapping.
            v = target[(rows[i]["assay"], rows[i]["mutant"])]
            raw_y[i] = v
            y[i] = (np.searchsorted(ordered, v, "left") + np.searchsorted(ordered, v, "right")) / (
                2 * len(ordered)
            )
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    for assigned in ["train", "validation", "cold"]:
        mask = roles == assigned
        np.save(root / f"{assigned}_features.npy", x[mask])
        np.save(root / f"{assigned}_assays.npy", assay_index[mask])
        write(root / f"{assigned}_rows.json", [r for r in rows if r["role"] == assigned])
        if assigned != "cold":
            np.save(root / f"{assigned}_targets.npy", y[mask])
            np.save(root / f"{assigned}_raw_targets.npy", raw_y[mask])
    report = dict(
        schema="minimol_fluoro_prepared_v1",
        rows=len(rows),
        role_counts={r: int(np.sum(roles == r)) for r in set(roles)},
        assay_counts=frame.DMS_id.value_counts().to_dict(),
        features=601,
        reference_reconstruction_exact=True,
        exact_full_sequence_roles_disjoint=True,
        position_set_groups_disjoint=True,
        cold_labels_returned=False,
        arrow_label_isolation_guarantee=False,
        scope="Cold labels not requested/used for fitting; Arrow filter pushdown is not byte-level isolation of mixed-shard numeric columns. Homologous proteins, not heldout family.",
        independent_test=False,
        protocol_sha256=sha(CONFIG),
        source_receipt_sha256=sha(SOURCE / "downloads.json"),
        code_sha256={p: sha(p) for p in [__file__, "src/minimol/fluoro_model.py"]},
        files={p.name: sha(p) for p in root.iterdir() if p.is_file()},
    )
    write(root / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="artifacts/fluoro_transfer_v1/data")
    prepare(p.parse_args().out)
