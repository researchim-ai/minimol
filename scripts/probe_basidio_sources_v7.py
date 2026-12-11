"""Bounded metadata-only Basidiomycota discovery; protect existing development/assessment."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from probe_gene_expansion_v4 import probe

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def assign_roles(results, blocked_genera, blocked_prefixes, existing_genera):
    genera, prefixes = set(blocked_genera) | set(existing_genera), set(blocked_prefixes)
    accepted = 0
    for r in results:
        if r["status"] != "METADATA_ONLY":
            continue
        tax = r["taxonomy"]
        new_genera = {t[-1] for t in tax}
        new_prefixes = set(r["source_prefixes"])
        if not tax or not all("Basidiomycota" in t for t in tax):
            r["role"] = "NOT_EXCLUSIVELY_BASIDIOMYCOTA"
        elif new_genera & genera or new_prefixes & prefixes:
            r["role"] = "EXCLUDED_TAXONOMY_OR_PREFIX_OVERLAP"
        elif accepted < 4:
            r["role"] = (
                "train_candidate" if accepted < 3 else "reserved_basidio_assessment_candidate"
            )
            genera |= new_genera
            prefixes |= new_prefixes
            accepted += 1
        else:
            r["role"] = "UNASSIGNED_METADATA_ONLY"
    return results


def run(out):
    catalog = Path("data/raw/carbon_training_catalog_v1/carbon_a_fungi.json")
    entries = json.loads(catalog.read_text())
    prior = json.loads(Path("configs/data/gene_expansion_v4.json").read_text())
    protected = {r["path"] for r in prior["results"]}
    protected |= {
        "train/fungi/seq_fungi_part14_sub9.parquet",
        "train/fungi/seq_fungi_part27_sub11.parquet",
        "train/fungi/seq_fungi_part28_sub20.parquet",
        "train/fungi/seq_fungi_part34_sub4.parquet",
    }
    groups = defaultdict(list)
    for r in entries:
        if r["path"] not in protected and r["size"] <= 500000000:
            groups[int(re.search(r"part(\d+)", r["path"])[1])].append(r)
    for values in groups.values():
        values.sort(key=lambda x: hashlib.sha256(("basidio_v7:" + x["path"]).encode()).digest())
    parts = sorted(groups, key=lambda x: hashlib.sha256(str(x).encode()).digest())
    chosen = []
    for rank in range(3):
        for part in parts:
            if rank < len(groups[part]) and len(chosen) < 48:
                chosen.append(groups[part][rank])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "selection.json",
        dict(
            candidates=chosen,
            catalog_sha256=sha(catalog),
            selection="part-stratified SHA256 input path order; at most48files under500MB, excluding known source files",
            label_columns_read=False,
            max_range_bytes_per_file=2 * 1024**2,
            max_workers=3,
        ),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(probe, chosen))
    rows = json.loads(Path("artifacts/gene_expansion_v4/data2/train_rows.json").read_text())
    existing_genera = {r["taxaonomy"][-1] for r in rows}
    prefixes = {r["record_id"].split(".")[0] for r in rows}
    blocked_genera = {"Mycena", "Coccidioides", "Pseudomassariella"}
    for r in prior["results"]:
        if r.get("role") in {"reserved_assessment_candidate", "new_development_candidate"}:
            prefixes |= set(r["source_prefixes"])
    rows = json.loads(Path("artifacts/gene_warmup_v1/data/validation_rows.json").read_text())
    prefixes |= {r["record_id"].split(".")[0] for r in rows}
    results = assign_roles(results, blocked_genera, prefixes, existing_genera)
    write(
        out / "report.json",
        dict(
            status="METADATA_ONLY_BASIDIOMYCOTA_SOURCE_PLAN",
            results=results,
            train_candidates=sum(r.get("role") == "train_candidate" for r in results),
            reserved_candidates=sum(
                r.get("role") == "reserved_basidio_assessment_candidate" for r in results
            ),
            actual_range_bytes=sum(r.get("range_bytes", 0) for r in results),
            metadata_only=True,
            label_columns_read=False,
            existing_assessment_opened=False,
            homology_audited=False,
            source_is_carbon_a_training_corpus=True,
            terms="LICENSES/Carbon_Training_Data_v1.md",
            runner_sha256=sha(__file__),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/gene_basidio_v7/discovery")
    run(parser.parse_args().out)
