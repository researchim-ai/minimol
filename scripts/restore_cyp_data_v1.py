"""Restore only checksummed reviewed CYP tables/rights snapshots into a research checkout."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ENDPOINTS = [
    "cyp2c9_substrate_carbonmangels",
    "cyp2c9_veith",
    "cyp2d6_substrate_carbonmangels",
    "cyp2d6_veith",
    "cyp3a4_substrate_carbonmangels",
    "cyp3a4_veith",
]
TABLES = {
    "report.json",
    "train.csv",
    "validation.csv",
    "quarantine.csv",
    "test_inputs.csv",
    "test_reference.csv",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore(bundle, workspace):
    root = Path(bundle).resolve()
    workspace = Path(workspace).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if m["schema"] != "minimol_cyp_reproduction_data_v1" or m["endpoints"] != ENDPOINTS:
        raise ValueError("reviewed six-endpoint data asset required")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("data asset symlinks refused")
    if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(m["files"]) | {
        "manifest.json"
    }:
        raise ValueError("unexpected data asset file")
    plan = []
    for name, digest in m["files"].items():
        rel = Path(name)
        source = (root / rel).resolve()
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not source.is_relative_to(root)
            or sha(source) != digest
        ):
            raise ValueError("data asset checksum/path mismatch")
        if rel.parts[:1] != ("artifacts",):
            continue
        table = (
            len(rel.parts) == 6
            and rel.parts[:4] == ("artifacts", "admet_canonical_v1", "prepare_agent_run", "data")
            and rel.parts[4] in ENDPOINTS
            and rel.name in TABLES
        )
        evidence = (
            len(rel.parts) == 4
            and rel.parts[:3] == ("artifacts", "tdc_rights_review_v1", "evidence")
            and rel.suffix == ".txt"
        )
        if not (table or evidence):
            raise ValueError("restore destination outside reviewed allowlist")
        dest = (workspace / rel).resolve()
        if not dest.is_relative_to(workspace / "artifacts"):
            raise ValueError("destination escapes artifact cache")
        if dest.exists() and sha(dest) != digest:
            raise ValueError("preserve different existing destination")
        plan.append((source, dest))
    for source, dest in plan:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(source, dest)
    return dict(
        status="RESTORED_REVIEWED_CYP_REPRODUCTION_INPUTS",
        files=len(plan),
        test_is_public_and_previously_consumed=True,
        no_new_independent_cohort=True,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--workspace", required=True)
    a = p.parse_args(argv)
    print(json.dumps(restore(a.bundle, a.workspace), indent=2))


if __name__ == "__main__":
    main()
