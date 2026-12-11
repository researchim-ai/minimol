"""Prepare broader TRAIN while preserving v2 data and all reserved-source boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prepare_gene_warmup_v1 import select, sha_bytes

from minimol.agent_rna import sha
from minimol.carbon_training_data import carbon_row, write


def selected_rows(path, indices):
    wanted, start = set(indices), 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        local = [i for i in range(batch.num_rows) if start + i in wanted]
        if local:
            for i, row in zip(local, batch.take(local).to_pylist(), strict=True):
                yield start + i, row
        start += batch.num_rows


def build(raw, out):
    old = Path("artifacts/gene_multigenus_v2/data")
    previous = json.loads((old / "report.json").read_text())
    for name, digest in previous["files"].items():
        if sha(old / name) != digest:
            raise ValueError("frozen v2 data changed")
    vr = Path(previous["validation_data"])
    if sha(vr / "report.json") != previous["validation_report_sha256"]:
        raise ValueError("frozen validation changed")
    source_plan = json.loads(Path("configs/data/gene_expansion_v4.json").read_text())
    allowed = {x["url"]: x for x in source_plan["results"] if x.get("role") == "train_candidate"}
    downloads = json.loads((Path(raw) / "download.json").read_text())
    if len(downloads) != 4 or {x["url"] for x in downloads} != set(allowed):
        raise ValueError("only four preassigned TRAIN sources may be prepared")
    selection = json.loads((old / "selection.json").read_text())
    tax = {tuple(x) for x in selection["train_taxonomy"]}
    forbidden_tax = {tuple(x) for x in selection["validation_taxonomy"]}
    for x in source_plan["results"]:
        if x.get("role") in {"reserved_assessment_candidate", "new_development_candidate"}:
            forbidden_tax |= {tuple(t) for t in x["taxonomy"]}
    rows = json.loads((old / "train_rows.json").read_text())
    selected, selected_metadata = [], []
    for entry in downloads:
        expected = allowed[entry["url"]]
        path = Path(entry["path"])
        if (
            entry["role"] != "train_candidate"
            or entry["upstream_split"] != "train"
            or path.stat().st_size != expected["size"]
            or sha(path) != entry["sha256"]
        ):
            raise ValueError("source receipt mismatch")
        metadata, indices = select(path, 512)
        source_tax = {tuple(x["taxaonomy"]) for x in metadata}
        if source_tax != {tuple(x) for x in expected["taxonomy"]} or source_tax & (
            tax | forbidden_tax
        ):
            raise ValueError("taxonomy metadata changed or intersects an existing/reserved group")
        tax |= source_tax
        selected.append((path, indices))
        selected_metadata.append(dict(path=str(path), indices=indices))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    n = len(rows) + 2048
    c = np.lib.format.open_memmap(
        out / "train_codes.npy", mode="w+", dtype=np.uint8, shape=(n, 98304)
    )
    y = np.lib.format.open_memmap(
        out / "train_labels.npy", mode="w+", dtype=np.uint8, shape=(n, 2, 98304)
    )
    c[: len(rows)] = np.load(old / "train_codes.npy", mmap_mode="r")
    y[: len(rows)] = np.load(old / "train_labels.npy", mmap_mode="r")
    for path, indices in selected:
        for index, row in selected_rows(path, indices):
            codes, _, binary, metadata = carbon_row(row)
            c[len(rows)], y[len(rows)] = codes, binary
            rows.append(dict(source_path=str(path), source_row=index, **metadata))
    if len(rows) != n:
        raise ValueError("missing selected rows")
    validation = np.load(vr / "validation_codes.npy", mmap_mode="r")
    forbidden_hash = {sha_bytes(x.tobytes()) for row in validation for x in np.split(row, 6)}
    if any(sha_bytes(x.tobytes()) in forbidden_hash for row in c for x in np.split(row, 6)):
        raise ValueError("TRAIN/VAL aligned16kb identity")
    train_prefixes = {x["record_id"].split(".")[0] for x in rows}
    val_rows = json.loads((vr / "validation_rows.json").read_text())
    if train_prefixes & {x["record_id"].split(".")[0] for x in val_rows}:
        raise ValueError("TRAIN/VAL accession prefix overlap")
    sums, count = np.zeros(2, np.float64), 0
    for codes, binary in zip(c, y, strict=True):
        mask = codes < 4
        sums += binary[:, mask].sum(1)
        count += int(mask.sum())
    c.flush()
    y.flush()
    write(out / "train_rows.json", rows)
    write(
        out / "selection.json",
        dict(
            new_sources=downloads,
            selected=selected_metadata,
            train_taxonomy=sorted(tax),
            validation_taxonomy=selection["validation_taxonomy"],
            reserved_sources_metadata_only=True,
            source_plan_sha256=sha("configs/data/gene_expansion_v4.json"),
        ),
    )
    write(
        out / "report.json",
        dict(
            schema="minimol_gene_expansion_data_v4",
            train_rows=n,
            train_genera=len({tuple(x["taxaonomy"])[-1] for x in rows}),
            train_prior=(sums / count).tolist(),
            validation_data=str(vr),
            validation_report_sha256=sha(vr / "report.json"),
            taxonomy_disjoint=True,
            source_prefixes_disjoint=True,
            aligned16kb_chunks_disjoint=True,
            reserved_sources_labels_read=False,
            assembly_mapping_known=False,
            homology_audited=False,
            independent_test=False,
            source_is_carbon_a_training_corpus=True,
            files={path.name: sha(path) for path in out.iterdir() if path.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(args.raw, args.out)
