"""Choose a larger single-assay source by metadata counts, never model scores."""

import re
from collections import Counter

from minimol.hub.chembl import get_json
from minimol.hub.core import cache_destination, write_json

PUBLIC_FIELDS = {"activity_id", "assay_chembl_id", "data_validity_comment", "potential_duplicate"}


def rank_assays(rows, minimum=300):
    seen = set()
    counts = Counter()
    rejected = 0
    for row in rows:
        if set(row) != PUBLIC_FIELDS:
            raise ValueError("metadata discovery must not contain measurements or structures")
        if row["activity_id"] in seen:
            raise ValueError("duplicate activity across API pages")
        seen.add(row["activity_id"])
        if row["data_validity_comment"] or row["potential_duplicate"]:
            rejected += 1
            continue
        counts[row["assay_chembl_id"]] += 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [dict(assay_id=k, eligible_activity_count=v) for k,v in ranked if v >= minimum], rejected


def eligible_assay(record, target):
    return (
        record.get("target_chembl_id") == target
        and record.get("assay_type") == "B"
        and record.get("confidence_score") == 9
        and record.get("variant_sequence") is None
    )


def discover(target, out, *, version="ChEMBL_37", minimum=300, max_rows=20000):
    if not re.fullmatch(r"CHEMBL\d+", target) or minimum < 20 or not 100 <= max_rows <= 50000:
        raise ValueError("canonical target and bounded metadata scan required")
    out = cache_destination(out, "artifacts")
    before, _ = get_json("status.json")
    if before["chembl_db_version"] != version:
        raise ValueError("release mismatch; explicitly review a new source version")
    target_record, _ = get_json(f"target/{target}.json")
    if target_record.get("target_type") != "SINGLE PROTEIN":
        raise ValueError("single protein required")
    rows, urls = [], []
    total = None
    while len(rows) < max_rows:
        page, url = get_json("activity.json", dict(
            target_chembl_id=target, standard_type="IC50", standard_units="nM", standard_relation="=",
            assay_type="B", only=",".join(sorted(PUBLIC_FIELDS)), order_by="activity_id",
            offset=len(rows), limit=min(1000, max_rows-len(rows)),
        ))
        if total is not None and page["page_meta"]["total_count"] != total:
            raise ValueError("activity population changed during metadata discovery")
        total = page["page_meta"]["total_count"]
        urls.append(url)
        if not page["activities"]:
            break
        rows.extend(page["activities"])
        if len(rows) >= total:
            break
    ranked, rejected = rank_assays(rows, minimum)
    candidates, selected = [], None
    full_scan = total is not None and len(rows) == total
    if full_scan:
        for item in ranked:
            assay, url = get_json(f"assay/{item['assay_id']}.json")
            urls.append(url)
            accepted = eligible_assay(assay, target)
            candidates.append(item | dict(eligible=accepted, metadata=assay))
            if accepted:
                selected = item
                break
    after, _ = get_json("status.json")
    if after["chembl_db_version"] != version:
        raise ValueError("release changed during discovery")
    report = dict(
        schema="minimol_chembl_metadata_discovery_v1",
        status="SELECTED_BY_METADATA" if selected else "NO_ELIGIBLE_SOURCE",
        target_id=target, target_name=target_record.get("pref_name"), version=version,
        selection_rule="largest clean equality-nM IC50 binding-assay count, min_count; confidence9; no explicit variant sequence; assayID tie-break",
        minimum_count=minimum, max_rows=max_rows, inspected_rows=len(rows), upstream_rows=total,
        full_scan=full_scan, quality_flagged_rows=rejected,
        selected=selected, ranked_eligible_counts=ranked, inspected_assay_metadata=candidates,
        source_urls=urls, outcome_values_loaded=False, model_scores_used=False,
        target_scope="one known target; no protein-family generalization claim",
    )
    out.mkdir(parents=True)
    write_json(out/"report.json", report)
    return report
