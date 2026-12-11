"""Acquire only assigned TRAIN sources and build a metadata-stratified Basidiomycota expansion."""

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prepare_gene_expansion_v4 import selected_rows

from minimol.agent_rna import sha
from minimol.carbon_targets_v2 import signed_occupancy_row as carbon_row
from minimol.carbon_training_data import write

PLAN = Path("configs/data/gene_basidio_v7.json")
RAW = Path("data/raw/gene_basidio_v7")
OUT = Path("artifacts/gene_basidio_v7/data2")
OLD = Path("artifacts/gene_expansion_v4/data2")


def select_balanced(metadata, count=512):
    groups = defaultdict(list)
    for i, row in enumerate(metadata):
        groups[row["taxaonomy"][-1]].append(i)
    for values in groups.values():
        values.sort(
            key=lambda i: hashlib.sha256(json.dumps(metadata[i], sort_keys=True).encode()).digest()
        )
    chosen = []
    while len(chosen) < count:
        changed = False
        for genus in sorted(groups):
            if groups[genus]:
                chosen.append(groups[genus].pop(0))
                changed = True
            if len(chosen) == count:
                break
        if not changed:
            raise ValueError("not enough metadata rows")
    return sorted(chosen)


def source_entries():
    plan = json.loads(PLAN.read_text())
    sources = [r for r in plan["results"] if r.get("role") == "train_candidate"]
    if not 2 <= len(sources) <= 3 or sum(r["size"] for r in sources) > 1500000000:
        raise ValueError("two or three assigned TRAIN-only sources within1.5GB required")
    return plan, sources


def select_target_indices(metadata, taxonomy, count=512):
    allowed = {tuple(t) for t in taxonomy}
    target = [i for i, row in enumerate(metadata) if tuple(row["taxaonomy"]) in allowed]
    return [target[j] for j in select_balanced([metadata[i] for i in target], count)]


def acquire_one(entry):
    path = RAW / Path(entry["path"]).name
    receipt = path.with_suffix(".receipt.json")
    if path.exists() and receipt.exists():
        r = json.loads(receipt.read_text())
        if r["url"] == entry["url"] and r["bytes"] == entry["size"] and sha(path) == r["sha256"]:
            return r
        raise ValueError("existing source differs from its receipt")
    partial = path.with_suffix(".partial")
    if path.exists() or partial.exists():
        raise ValueError("preserve existing unverified source/partial")
    size, digest, tick = 0, hashlib.sha256(), time.monotonic()
    with urllib.request.urlopen(entry["url"], timeout=30) as response, partial.open("xb") as handle:
        while block := response.read(1024**2):
            size += len(block)
            if size > entry["size"] or time.monotonic() - tick > 240:
                raise ValueError("source byte/time budget exceeded")
            handle.write(block)
            digest.update(block)
    if size != entry["size"]:
        raise ValueError("source size changed")
    partial.rename(path)
    r = dict(
        path=str(path),
        url=entry["url"],
        bytes=size,
        sha256=digest.hexdigest(),
        upstream_xet=entry["xetHash"],
        taxonomy=entry["taxonomy"],
        role="train_candidate",
        upstream_split="train",
        source_plan_sha256=sha(PLAN),
    )
    write(receipt, r)
    print(json.dumps(r), flush=True)
    return r


def acquire():
    _, entries = source_entries()
    if shutil.disk_usage(".").free < 8 * 1024**3:
        raise ValueError("8GiB free disk required for bounded acquisition/preparation")
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(acquire_one, entries))
    write(RAW / "download.json", receipts)


def prepare():
    audit = json.loads(
        Path("artifacts/gene_basidio_v7/signed_codes_reference_audit.json").read_text()
    )
    if audit["status"] != "PASS_ORIGINAL_REFERENCE_NONZERO_CDS_MAPPING":
        raise ValueError("original-reference ±2 target validation required")
    plan, entries = source_entries()
    expected = {r["url"]: r for r in entries}
    downloads = json.loads((RAW / "download.json").read_text())
    if len(downloads) != len(entries) or {r["url"] for r in downloads} != set(expected):
        raise ValueError("only preassigned TRAIN sources may enter preparation")
    old_report = json.loads((OLD / "report.json").read_text())
    for name, digest in old_report["files"].items():
        if sha(OLD / name) != digest:
            raise ValueError("existing frozen TRAIN changed")
    rows = json.loads((OLD / "train_rows.json").read_text())
    genera = {r["taxaonomy"][-1] for r in rows}
    prefixes = {r["record_id"].split(".")[0] for r in rows}
    blocked_genera = {"Mycena", "Coccidioides", "Pseudomassariella"}
    blocked_prefixes = set()
    for r in plan["results"]:
        if r.get("role") == "reserved_basidio_assessment_candidate":
            blocked_genera |= {t[-1] for t in r.get("target_taxonomy", r["taxonomy"])}
            blocked_prefixes |= set(r.get("target_prefixes", r["source_prefixes"]))
    for genus, path in [
        ("coccidioides", Path("artifacts/gene_warmup_v1/data")),
        ("mycena", Path("artifacts/mycena_development_v1/data")),
    ]:
        meta = (
            json.loads((path / "validation_rows.json").read_text())
            if genus == "coccidioides"
            else [
                x["metadata"]
                for x in json.loads((path.parent / "selection.json").read_text())["chosen"]
            ]
        )
        blocked_prefixes |= {r["record_id"].split(".")[0] for r in meta}
    selected = []
    for r in downloads:
        e, path = expected[r["url"]], Path(r["path"])
        if (
            r["role"] != "train_candidate"
            or r["upstream_split"] != "train"
            or sha(path) != r["sha256"]
            or path.stat().st_size != e["size"]
        ):
            raise ValueError("source receipt mismatch")
        metadata = []
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1024, columns=["record_id", "taxaonomy", "start", "end"]
        ):
            metadata.extend(batch.to_pylist())
        tax = {tuple(x["taxaonomy"]) for x in metadata}
        target_tax = {t for t in tax if "Basidiomycota" in t}
        target_metadata = [x for x in metadata if tuple(x["taxaonomy"]) in target_tax]
        new_genera = {t[-1] for t in target_tax}
        new_prefixes = {x["record_id"].split(".")[0] for x in target_metadata}
        if (
            tax != {tuple(t) for t in e["taxonomy"]}
            or target_tax != {tuple(t) for t in e["target_taxonomy"]}
            or not all(plan["target_class"] in t for t in target_tax)
            or {t[-1] for t in tax} & blocked_genera
            or new_genera & (genera | blocked_genera)
            or new_prefixes & (prefixes | blocked_prefixes)
        ):
            raise ValueError("source taxonomy/prefix changed or overlaps existing/reserved groups")
        genera |= new_genera
        prefixes |= new_prefixes
        indices = select_target_indices(metadata, e["target_taxonomy"])
        selected.append(
            dict(
                path=str(path),
                indices=indices,
                genus_counts=dict(Counter(metadata[i]["taxaonomy"][-1] for i in indices)),
            )
        )
    OUT.mkdir(parents=True, exist_ok=False)
    write(
        OUT / "input_selection.json",
        dict(
            sources=downloads,
            selected=selected,
            source_plan_sha256=sha(PLAN),
            parent_data_report_sha256=sha(OLD / "report.json"),
            selection="genus round-robin metadata SHA256, before target decoding",
            reserved_labels_read=False,
        ),
    )
    n = len(rows) + 512 * len(selected)
    c = np.lib.format.open_memmap(
        OUT / "train_codes.npy", mode="w+", dtype=np.uint8, shape=(n, 98304)
    )
    y = np.lib.format.open_memmap(
        OUT / "train_labels.npy", mode="w+", dtype=np.uint8, shape=(n, 2, 98304)
    )
    c[: len(rows)] = np.load(OLD / "train_codes.npy", mmap_mode="r")
    y[: len(rows)] = np.load(OLD / "train_labels.npy", mmap_mode="r")
    raw_counts = Counter()
    for source in selected:
        for index, row in selected_rows(source["path"], source["indices"]):
            codes, raw, binary, metadata = carbon_row(row)
            values, counts = np.unique(raw, return_counts=True)
            raw_counts.update({str(k): int(v) for k, v in zip(values, counts, strict=True)})
            c[len(rows)], y[len(rows)] = codes, binary
            rows.append(dict(source_path=source["path"], source_row=index, **metadata))
    if len(rows) != n:
        raise ValueError("selected rows missing")
    needles = []
    lookup = np.array([3, 2, 1, 0, 4], np.uint8)
    for path in [
        Path("artifacts/gene_warmup_v1/data"),
        Path("artifacts/mycena_development_v1/data"),
    ]:
        vc = np.load(path / "validation_codes.npy", mmap_mode="r")
        offsets = json.loads((path / "validation_offsets.json").read_text())
        for i, offset in enumerate(offsets):
            core = vc[i, offset : offset + 16384]
            needles += [core.tobytes(), lookup[core[::-1]].tobytes()]
    prior, known = np.zeros(2, np.float64), 0
    for codes, binary in zip(c, y, strict=True):
        text = codes.tobytes()
        if any(text.find(needle) >= 0 for needle in needles):
            raise ValueError("exact scoring core occurs inside TRAIN in forward/RC orientation")
        keep = codes < 4
        prior += binary[:, keep].sum(1)
        known += int(keep.sum())
    c.flush()
    y.flush()
    write(OUT / "train_rows.json", rows)
    write(
        OUT / "report.json",
        dict(
            schema="minimol_basidio_expanded_train_v7",
            train_rows=n,
            new_selected_raw_label_counts=dict(raw_counts),
            label_normalization="signed occupancy raw!=0; allowed integer codes-2,-1,0,1,2; every row checked against gene_ratio",
            signed_reference_audit_sha256=sha(
                "artifacts/gene_basidio_v7/signed_codes_reference_audit.json"
            ),
            train_genera=len({r["taxaonomy"][-1] for r in rows}),
            genus_row_counts=dict(Counter(r["taxaonomy"][-1] for r in rows)),
            basidio_rows=sum("Basidiomycota" in r["taxaonomy"] for r in rows),
            train_prior=(prior / known).tolist(),
            exact_scoring_cores_absent_both_orientations=True,
            parent_rows_preserved=True,
            reserved_labels_read=False,
            homology_audited=False,
            assembly_mapping_known=False,
            independent_test=False,
            source_is_carbon_a_training_corpus=True,
            files={p.name: sha(p) for p in OUT.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["acquire", "prepare"])
    args = parser.parse_args()
    {"acquire": acquire, "prepare": prepare}[args.stage]()
