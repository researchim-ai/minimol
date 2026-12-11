"""Freeze a genus-separated binary-CDS development pilot before fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from minimol.agent_rna import sha
from minimol.carbon_training_data import carbon_row, write


def select(path, count):
    metadata = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=64, columns=["record_id", "taxaonomy", "start", "end"]
    ):
        metadata.extend(batch.to_pylist())
    ordered = sorted(
        range(len(metadata)),
        key=lambda i: hashlib.sha256(json.dumps(metadata[i], sort_keys=True).encode()).digest(),
    )
    chosen = sorted(ordered[:count])
    if len(chosen) != count:
        raise ValueError("enough source rows required")
    return metadata, chosen


def build(out):
    train = Path("data/raw/carbon_training_pilot_v1/carbon_a_fungi.parquet")
    validation = Path("data/raw/gene_warmup_v1/validation_source.parquet")
    r = json.loads(Path("data/raw/gene_warmup_v1/download.json").read_text())
    if (
        sha(train) != "25e56e6f10b562b09618fe0010e026a52c3c32568a14558240433391f5199911"
        or sha(validation) != r["sha256"]
    ):
        raise ValueError("downloaded TRAIN corpus bytes changed")
    tm, ti = select(train, 512)
    vm, vi = select(validation, 32)
    tax = [{tuple(row["taxaonomy"]) for row in m} for m in [tm, vm]]
    prefixes = [{row["record_id"].split(".")[0] for row in m} for m in [tm, vm]]
    if len(tax[0]) != 1 or len(tax[1]) != 1 or tax[0] & tax[1] or prefixes[0] & prefixes[1]:
        raise ValueError("disjoint taxonomy and conservative source prefixes required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "input_selection.json",
        dict(
            train_indices=ti,
            validation_indices=vi,
            train_taxonomy=[list(x) for x in tax[0]],
            validation_taxonomy=[list(x) for x in tax[1]],
            train_prefixes=sorted(prefixes[0]),
            validation_prefixes=sorted(prefixes[1]),
            selection="SHA256 metadata order before target decoding; publisher TRAIN shards only",
            record_id_suffix_is_not_independent_contig=True,
            assembly_mapping_known=False,
        ),
    )
    full_hashes = {}
    crop_hashes = {}
    prior = np.zeros(2, np.float64)
    valid_count = 0
    for split, path, indices in [("train", train, ti), ("validation", validation, vi)]:
        codes = np.lib.format.open_memmap(
            out / f"{split}_codes.npy", mode="w+", dtype=np.uint8, shape=(len(indices), 98304)
        )
        labels = np.lib.format.open_memmap(
            out / f"{split}_labels.npy", mode="w+", dtype=np.uint8, shape=(len(indices), 2, 98304)
        )
        by_row = {k: i for i, k in enumerate(indices)}
        row_id = 0
        metadata = []
        hashes = set()
        chunks = set()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            for row in batch.to_pylist():
                if row_id in by_row:
                    i = by_row[row_id]
                    c, _, b, m = carbon_row(row)
                    codes[i] = c
                    labels[i] = b
                    metadata.append(dict(source_row=row_id, **m))
                    hashes.add(sha_bytes(c.tobytes()))
                    for j in range(0, 98304, 16384):
                        chunks.add(sha_bytes(c[j : j + 16384].tobytes()))
                    if split == "train":
                        keep = c < 4
                        prior += b[:, keep].sum(1)
                        valid_count += int(keep.sum())
                row_id += 1
        codes.flush()
        labels.flush()
        del codes, labels
        if len(metadata) != len(indices):
            raise ValueError("all selected windows must be retained")
        write(out / f"{split}_rows.json", metadata)
        full_hashes[split] = hashes
        crop_hashes[split] = chunks
    if (
        full_hashes["train"] & full_hashes["validation"]
        or crop_hashes["train"] & crop_hashes["validation"]
    ):
        raise ValueError("exact full-window or aligned16kb overlap across development partitions")
    n = 32
    offsets = [
        int(sha_bytes(json.dumps(vm[i], sort_keys=True).encode())[:8], 16) % (81920 // 16 + 1) * 16
        for i in vi
    ]
    write(out / "validation_offsets.json", offsets)
    write(
        out / "report.json",
        dict(
            schema="minimol_gene_warmup_data_v1",
            train_rows=512,
            validation_rows=n,
            source_paths=dict(train=str(train), validation=str(validation)),
            source_sha256=dict(train=sha(train), validation=sha(validation)),
            train_prior=(prior / valid_count).tolist(),
            taxonomy_disjoint=True,
            source_prefixes_disjoint=True,
            exact_full_windows_disjoint=True,
            aligned16kb_chunks_disjoint=True,
            homology_holdout=False,
            source_is_carbon_a_training_corpus=True,
            independent_test=False,
            genus_transfer_development=True,
            targets="union-isoform binaryCDS only; no gene/phase/splice labels",
            files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
        ),
    )


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    build(a.out)
