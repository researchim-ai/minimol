"""Freeze a Mycena-class-aligned TRAIN plan before any new sequence/target acquisition."""

import json
from pathlib import Path

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def run():
    root = Path("artifacts/gene_basidio_v7")
    source = root / "row_filtered_plan.json"
    plan = json.loads(source.read_text())
    accepted = 0
    for r in plan["results"]:
        if r["role"] == "reserved_basidio_assessment_candidate":
            continue
        if r["role"] in {"EXCLUDED_TAXONOMY_OR_PREFIX_OVERLAP", "TOO_FEW_TARGET_ROWS"}:
            continue
        if all("Agaricomycetes" in t for t in r["target_taxonomy"]) and accepted < 3:
            r["role"] = "train_candidate"
            accepted += 1
        else:
            r["role"] = "AVAILABLE_METADATA_ONLY_NOT_SELECTED"
    if accepted != 3:
        raise ValueError("three class-matched TRAIN sources required")
    plan.update(
        status="CLASS_MATCHED_ROW_FILTERED_TRAIN_PLAN_FROZEN_BEFORE_ACQUISITION",
        target_class="Agaricomycetes",
        previous_metadata_plan_sha256=sha(source),
        selection="first3eligible Agaricomycetes source groups in original metadata order; keep preassigned assessment unchanged",
        train_candidates=accepted,
        runner_sha256=sha(__file__),
    )
    write(root / "acquisition_plan.json", plan)
    Path("configs/data/gene_basidio_v7.json").write_text(json.dumps(plan, indent=2) + "\n")
    for r in plan["results"]:
        if r["role"] in {"train_candidate", "reserved_basidio_assessment_candidate"}:
            print(r["role"], r["target_taxon_counts"], flush=True)


if __name__ == "__main__":
    run()
