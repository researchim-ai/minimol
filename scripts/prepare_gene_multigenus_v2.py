"""Extend frozen v1 TRAIN with two genera; preserve validation bytes and coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prepare_gene_warmup_v1 import select, sha_bytes

from minimol.agent_rna import sha
from minimol.carbon_training_data import carbon_row, write


def selected_rows(path, indices):
    """Decode only selected Arrow rows, never all label vectors into Python."""
    wanted = set(indices)
    start = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        local = [i for i in range(batch.num_rows) if start + i in wanted]
        for i, row in zip(local, batch.take(local).to_pylist(), strict=True):
            yield start + i, row
        start += batch.num_rows


def build(raw, out):
    old = Path("artifacts/gene_warmup_v1/data")
    prior = json.loads((old / "report.json").read_text())
    for name, digest in prior["files"].items():
        if sha(old / name) != digest:
            raise ValueError("frozen v1 data changed")
    sources = json.loads((Path(raw) / "download.json").read_text())
    if len(sources) != 2 or any(x["upstream_split"] != "train" for x in sources):
        raise ValueError("two publisher TRAIN shards required")
    selection = json.loads((old / "input_selection.json").read_text())
    val_tax = {tuple(x) for x in selection["validation_taxonomy"]}
    val_prefixes = set(selection["validation_prefixes"])
    train_tax = {tuple(x) for x in selection["train_taxonomy"]}
    train_prefixes = set(selection["train_prefixes"])
    chosen = []
    for source in sources:
        path = Path(source["path"])
        if sha(path) != source["sha256"]:
            raise ValueError("source bytes changed")
        metadata, indices = select(path, 512)
        tax = {tuple(x["taxaonomy"]) for x in metadata}
        prefixes = {x["record_id"].split(".")[0] for x in metadata}
        if (
            len(tax) != 1
            or tax & (val_tax | train_tax)
            or prefixes & (val_prefixes | train_prefixes)
        ):
            raise ValueError("source genus/prefix overlap")
        train_tax |= tax
        train_prefixes |= prefixes
        chosen.append((path, indices))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    n = 1536
    codes = np.lib.format.open_memmap(
        out / "train_codes.npy", mode="w+", dtype=np.uint8, shape=(n, 98304)
    )
    labels = np.lib.format.open_memmap(
        out / "train_labels.npy", mode="w+", dtype=np.uint8, shape=(n, 2, 98304)
    )
    codes[:512] = np.load(old / "train_codes.npy", mmap_mode="r")
    labels[:512] = np.load(old / "train_labels.npy", mmap_mode="r")
    rows = json.loads((old / "train_rows.json").read_text())
    for path, indices in chosen:
        for index, row in selected_rows(path, indices):
            c, _, b, metadata = carbon_row(row)
            codes[len(rows)], labels[len(rows)] = c, b
            rows.append(dict(source_path=str(path), source_row=index, **metadata))
    if len(rows) != n:
        raise ValueError("missing selected rows")
    vc = np.load(old / "validation_codes.npy", mmap_mode="r")
    forbidden = {sha_bytes(x.tobytes()) for row in vc for x in np.split(row, 6)}
    if any(sha_bytes(x.tobytes()) in forbidden for row in codes for x in np.split(row, 6)):
        raise ValueError("aligned 16kb TRAIN/VAL identity")
    sums, count = np.zeros(2, np.float64), 0
    for c, y in zip(codes, labels, strict=True):
        mask = c < 4
        sums += y[:, mask].sum(1)
        count += int(mask.sum())
    codes.flush()
    labels.flush()
    write(out / "train_rows.json", rows)
    write(
        out / "selection.json",
        dict(
            sources=sources,
            selected_indices=[x[1] for x in chosen],
            train_taxonomy=sorted(train_tax),
            validation_taxonomy=sorted(val_tax),
            validation_data=str(old),
            selection="v1 metadata SHA256 selection, before target decode",
        ),
    )
    write(
        out / "report.json",
        dict(
            schema="minimol_gene_multigenus_v2",
            train_rows=n,
            train_genera=3,
            train_prior=(sums / count).tolist(),
            validation_data=str(old),
            validation_report_sha256=sha(old / "report.json"),
            source_prefixes_disjoint=True,
            taxonomy_disjoint=True,
            aligned16kb_chunks_disjoint=True,
            independent_test=False,
            source_is_carbon_a_training_corpus=True,
            assembly_mapping_known=False,
            files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(args.raw, args.out)
