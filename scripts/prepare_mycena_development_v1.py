"""Freeze input-only Mycena cores, acquire only that source, then decode selected targets."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prepare_gene_expansion_v4 import selected_rows
from probe_gene_expansion_v4 import RangeFile

from minimol.agent_rna import sha
from minimol.carbon_training_data import carbon_row, write

ROOT = Path("artifacts/mycena_development_v1")
RAW = Path("data/raw/mycena_development_v1")
COLUMNS = ["record_id", "taxaonomy", "start", "end"]


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()


def select_cores(metadata, count=32):
    groups = {}
    for i, row in enumerate(metadata):
        if row["end"] - row["start"] != 98304:
            raise ValueError("full window coordinates required")
        groups.setdefault(row["record_id"].split(".")[0], []).append(i)
    for rows in groups.values():
        rows.sort(key=lambda i: key(metadata[i]))
    prefixes = sorted(groups, key=key)
    chosen, occupied = [], {p: [] for p in prefixes}
    while len(chosen) < count:
        added = False
        for prefix in prefixes:
            while groups[prefix]:
                index = groups[prefix].pop(0)
                start = metadata[index]["start"] + 40960
                end = start + 16384
                if any(start < b and a < end for a, b in occupied[prefix]):
                    continue
                chosen.append(
                    dict(
                        source_row=index,
                        metadata=metadata[index],
                        prefix=prefix,
                        core_offset=40960,
                        core_start=start,
                        core_end=end,
                    )
                )
                occupied[prefix].append((start, end))
                added = True
                break
            if len(chosen) == count:
                break
        if not added:
            raise ValueError("not enough nonoverlapping cores")
    return chosen


def freeze():
    plan = json.loads(Path("configs/data/gene_expansion_v4.json").read_text())
    source = next(x for x in plan["results"] if x.get("role") == "new_development_candidate")
    if {t[-1] for t in source["taxonomy"]} != {"Mycena"}:
        raise ValueError("only preassigned Mycena development may be opened")
    remote = RangeFile(source["url"], source["size"])
    metadata = []
    for batch in pq.ParquetFile(remote).iter_batches(batch_size=1024, columns=COLUMNS):
        metadata.extend(batch.to_pylist())
    if len(metadata) != source["rows"]:
        raise ValueError("source metadata count changed")
    if {tuple(x["taxaonomy"]) for x in metadata} != {tuple(x) for x in source["taxonomy"]} or {
        x["record_id"].split(".")[0] for x in metadata
    } != set(source["source_prefixes"]):
        raise ValueError("source taxonomy or prefix inventory changed")
    chosen = select_cores(metadata)
    train_metadata = json.loads(
        Path("artifacts/gene_expansion_v4/data2/train_rows.json").read_text()
    )
    old_val = json.loads(Path("artifacts/gene_warmup_v1/data/validation_rows.json").read_text())
    blocked_prefix = {x["record_id"].split(".")[0] for x in train_metadata + old_val}
    blocked_tax = {tuple(x["taxaonomy"]) for x in train_metadata + old_val}
    if blocked_prefix & {x["prefix"] for x in chosen} or blocked_tax & {
        tuple(x["taxaonomy"]) for x in metadata
    }:
        raise ValueError("new source intersects TRAIN or old validation")
    ROOT.mkdir(parents=True, exist_ok=False)
    write(
        ROOT / "selection.json",
        dict(
            source=source,
            metadata=metadata,
            chosen=chosen,
            metadata_range_bytes=remote.received,
            label_columns_decoded=False,
            selection="metadata SHA256 order; prefix round-robin; nonoverlapping central16kb cores",
            scoring_core_bp=16384,
            edge_exclusion_bp=256,
            threshold=0.5,
            independent_test=False,
            upstream_split="train",
            reserved_assessment_opened=False,
        ),
    )
    checkpoints = {}
    for variant in ["control", "recurrent"]:
        path = Path("artifacts/gene_context_v3") / variant
        report = json.loads((path / "report.json").read_text())
        if sha(path / "best.pt") != report["model_sha256"]:
            raise ValueError("own checkpoint changed")
        checkpoints[variant] = dict(
            path=str(path / "best.pt"),
            sha256=report["model_sha256"],
            parameters=report["parameters"],
        )
    files = [
        __file__,
        "scripts/benchmark_mycena_development_v1.py",
        "scripts/train_gene_warmup_v1.py",
        "scripts/train_gene_context_v3.py",
        "scripts/assess_gene_context_v3.py",
        "scripts/probe_gene_expansion_v4.py",
        "scripts/prepare_gene_expansion_v4.py",
        "src/minimol/gene_warmup_model.py",
        "src/minimol/gene_context_model.py",
        "src/minimol/carbon_training_data.py",
    ]
    inventory = json.loads(
        Path("artifacts/carbon_cds_diagnostic_v1/carbon_a/model_inventory.json").read_text()
    )
    carbon = Path("/home/user/workspace/models/Carbon-A-1.2B")
    for name, digest in inventory.items():
        if sha(carbon / name) != digest:
            raise ValueError("previously inventoried Carbon local model/code changed")
    write(
        ROOT / "protocol.json",
        dict(
            schema="minimol_mycena_development_v1",
            selection_sha256=sha(ROOT / "selection.json"),
            checkpoints=checkpoints,
            carbon_path=str(carbon),
            carbon_inventory=inventory,
            code_sha256={str(Path(f)): sha(f) for f in files},
            own_contexts=[16384, 32768],
            own_modes=["native", "fixed_rc_probability_average"],
            carbon_native_context_bp=98304,
            scoring_context_bp=16384,
            threshold=0.5,
            edge_exclusion_bp=256,
            train_data_report_sha256=sha("artifacts/gene_expansion_v4/data2/report.json"),
            train_prior_data_report_sha256=sha("artifacts/gene_multigenus_v2/data/report.json"),
            maximum_worker_seconds=360,
            independent_test=False,
            fit=False,
            calibration=False,
            reserved_assessment_opened=False,
            exposure="Mycena absent from our TRAIN but part of publisher TRAIN for Carbon-A",
        ),
    )


def acquire():
    p = json.loads((ROOT / "selection.json").read_text())
    protocol = json.loads((ROOT / "protocol.json").read_text())
    if sha(ROOT / "selection.json") != protocol["selection_sha256"]:
        raise ValueError("frozen selection changed before acquisition")
    entry = p["source"]
    if entry["role"] != "new_development_candidate" or entry["size"] != 180297866:
        raise ValueError("only the frozen Mycena source is authorized here")
    RAW.mkdir(parents=True, exist_ok=False)
    path = RAW / "source.parquet"
    digest, size, tick = hashlib.sha256(), 0, time.monotonic()
    with (
        urllib.request.urlopen(entry["url"], timeout=30) as response,
        path.with_suffix(".partial").open("xb") as handle,
    ):
        while block := response.read(1024**2):
            size += len(block)
            if size > entry["size"] or time.monotonic() - tick > 180:
                raise ValueError("download byte/time budget exceeded")
            handle.write(block)
            digest.update(block)
    if size != entry["size"]:
        raise ValueError("source size changed")
    path.with_suffix(".partial").rename(path)
    write(
        RAW / "download.json",
        dict(
            path=str(path),
            url=entry["url"],
            bytes=size,
            sha256=digest.hexdigest(),
            upstream_xet=entry["xetHash"],
            role="development_validation",
            upstream_split="train",
            selection_sha256=sha(ROOT / "selection.json"),
        ),
    )


def prepare():
    selection = json.loads((ROOT / "selection.json").read_text())
    protocol = json.loads((ROOT / "protocol.json").read_text())
    receipt = json.loads((RAW / "download.json").read_text())
    if (
        sha(ROOT / "selection.json") != protocol["selection_sha256"]
        or receipt["selection_sha256"] != protocol["selection_sha256"]
    ):
        raise ValueError("pre-target selection changed")
    for name, digest in protocol["code_sha256"].items():
        if sha(name) != digest:
            raise ValueError("source changed before label decoding")
    path = Path(receipt["path"])
    if sha(path) != receipt["sha256"]:
        raise ValueError("download changed")
    data = ROOT / "data"
    data.mkdir(exist_ok=False)
    chosen = selection["chosen"]
    mapping = {x["source_row"]: i for i, x in enumerate(chosen)}
    codes = np.empty((len(chosen), 98304), np.uint8)
    labels = np.empty((len(chosen), 2, 98304), np.uint8)
    retained = set()
    for index, row in selected_rows(path, list(mapping)):
        i = mapping[index]
        if any(row[k] != chosen[i]["metadata"][k] for k in COLUMNS):
            raise ValueError("selected source metadata changed")
        codes[i], _, labels[i], _ = carbon_row(row)
        retained.add(index)
    if retained != set(mapping):
        raise ValueError("selected rows missing")
    # Exhaustive exact-core substring audit in both orientations, including unaligned starts.
    lookup = np.array([3, 2, 1, 0, 4], np.uint8)
    cores = codes[:, 40960 : 40960 + 16384]
    needles = [x.tobytes() for x in cores] + [lookup[x[::-1]].tobytes() for x in cores]
    if sha("artifacts/gene_expansion_v4/data2/report.json") != protocol["train_data_report_sha256"]:
        raise ValueError("TRAIN report changed before overlap audit")
    train_report = json.loads(Path("artifacts/gene_expansion_v4/data2/report.json").read_text())
    train_sha = sha("artifacts/gene_expansion_v4/data2/train_codes.npy")
    if train_sha != train_report["files"]["train_codes.npy"]:
        raise ValueError("TRAIN codes changed before overlap audit")
    train = np.load("artifacts/gene_expansion_v4/data2/train_codes.npy", mmap_mode="r")
    for row in train:
        text = row.tobytes()
        if any(text.find(needle) >= 0 for needle in needles):
            raise ValueError("exact forward/RC scoring core occurs inside TRAIN")
    np.save(data / "validation_codes.npy", codes)
    np.save(data / "validation_labels.npy", labels)
    write(data / "validation_offsets.json", [40960] * len(chosen))
    write(
        data / "report.json",
        dict(
            schema="minimol_mycena_prepared_v1",
            rows=len(chosen),
            source_sha256=receipt["sha256"],
            selection_sha256=protocol["selection_sha256"],
            protocol_sha256=sha(ROOT / "protocol.json"),
            scoring_cores_nonoverlapping=True,
            exact_16kb_core_absent_from_train_both_orientations=True,
            train_codes_sha256=train_sha,
            homology_audited=False,
            assembly_mapping_known=False,
            independent_test=False,
            files={p.name: sha(p) for p in data.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "acquire", "prepare"])
    args = parser.parse_args()
    {"freeze": freeze, "acquire": acquire, "prepare": prepare}[args.stage]()
