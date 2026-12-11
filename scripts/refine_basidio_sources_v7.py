"""Select Basidiomycota rows inside mixed publisher shards using input metadata only."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from probe_gene_expansion_v4 import RangeFile

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def refine(entry):
    remote = RangeFile(entry["url"], entry["size"])
    rows = []
    for batch in pq.ParquetFile(remote).iter_batches(
        batch_size=1024, columns=["record_id", "taxaonomy", "start", "end"]
    ):
        rows.extend(batch.to_pylist())
    target = [i for i, row in enumerate(rows) if "Basidiomycota" in row["taxaonomy"]]
    selected_taxonomy = sorted({tuple(rows[i]["taxaonomy"]) for i in target})
    return dict(
        **{k: v for k, v in entry.items() if k != "role"},
        target_taxonomy=selected_taxonomy,
        target_rows=len(target),
        target_taxon_counts=dict(Counter(rows[i]["taxaonomy"][-1] for i in target)),
        target_prefixes=sorted({rows[i]["record_id"].split(".")[0] for i in target}),
        refinement_range_bytes=remote.received,
        role="UNASSIGNED_METADATA_ONLY",
    )


def run():
    root = Path("artifacts/gene_basidio_v7")
    discovery = json.loads((root / "discovery/report.json").read_text())
    blocked = {"Mycena", "Coccidioides", "Pseudomassariella"}
    old_rows = json.loads(Path("artifacts/gene_expansion_v4/data2/train_rows.json").read_text())
    existing_genera = {r["taxaonomy"][-1] for r in old_rows}
    prefixes = {r["record_id"].split(".")[0] for r in old_rows}
    prior = json.loads(Path("configs/data/gene_expansion_v4.json").read_text())
    for r in prior["results"]:
        if r.get("role") in {"reserved_assessment_candidate", "new_development_candidate"}:
            prefixes |= set(r["source_prefixes"])
    vr = json.loads(Path("artifacts/gene_warmup_v1/data/validation_rows.json").read_text())
    prefixes |= {r["record_id"].split(".")[0] for r in vr}
    candidates = [
        r
        for r in discovery["results"]
        if r["status"] == "METADATA_ONLY"
        and any("Basidiomycota" in t for t in r["taxonomy"])
        and not {t[-1] for t in r["taxonomy"]} & blocked
    ][:12]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(refine, candidates))
    seen_genera, accepted = set(existing_genera) | blocked, 0
    for r in results:
        groups = {t[-1] for t in r["target_taxonomy"]}
        pp = set(r["target_prefixes"])
        if r["target_rows"] < 512:
            r["role"] = "TOO_FEW_TARGET_ROWS"
        elif groups & seen_genera or pp & prefixes:
            r["role"] = "EXCLUDED_TAXONOMY_OR_PREFIX_OVERLAP"
        elif accepted < 4:
            r["role"] = (
                "train_candidate" if accepted < 3 else "reserved_basidio_assessment_candidate"
            )
            seen_genera |= groups
            prefixes |= pp
            accepted += 1
    if accepted < 3:
        raise ValueError(
            "at least three disjoint eligible source groups required before acquisition"
        )
    plan = dict(
        status="ROW_FILTERED_METADATA_ONLY_BASIDIOMYCOTA_PLAN",
        results=results,
        train_candidates=sum(r["role"] == "train_candidate" for r in results),
        reserved_candidates=sum(
            r["role"] == "reserved_basidio_assessment_candidate" for r in results
        ),
        mixed_source_allowed=True,
        selection="metadata-only Basidiomycota rows, no whole-file clade assumption",
        label_columns_read=False,
        existing_assessment_opened=False,
        homology_audited=False,
        source_is_carbon_a_training_corpus=True,
        discovery_report_sha256=sha(root / "discovery/report.json"),
        runner_sha256=sha(__file__),
        terms="LICENSES/Carbon_Training_Data_v1.md",
    )
    write(root / "row_filtered_plan.json", plan)
    Path("configs/data/gene_basidio_v7.json").write_text(json.dumps(plan, indent=2) + "\n")
    for r in results:
        if r["role"] in {"train_candidate", "reserved_basidio_assessment_candidate"}:
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in ["role", "path", "target_rows", "target_taxon_counts", "size"]
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()
