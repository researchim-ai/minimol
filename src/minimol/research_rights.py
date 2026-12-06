"""Endpoint-specific TDC rights review and metadata-only preflight; not a legal sandbox."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

POLICY = WORKSPACE / "configs/rights/tdc_admet_v1.json"
FIT_OPERATIONS = {
    "solv.screen", "solv.confirm",
    "b3db.screen",
    "b3db.confirm",
    "bbb.train", "bbb.controls", "lipo.train", "lipo.controls",
    "admet.continuous.train", "admet.continuous.controls", "admet.rank.train", "admet.rank.controls",
    "ml.baseline", "ml.compare", "ml.neural", "ml.regression.train", "ml.series.run",
    "llm.train", "llm.pilot.train", "rank.assay.train", "rank.assay.controls",
}
LINK_KEYS = {"config", "protocol", "data", "assembly", "bundle", "export", "source", "sources",
             "source_lock", "lock", "manifest", "source_manifest", "dataset", "local_path", "payload",
             "train_file", "train_path", "training", "input", "run", "path"}


def load_policy(path=POLICY):
    policy = read_json(path)
    if policy.get("schema") != "minimol_tdc_rights_policy_v1":
        raise ValueError("reviewed endpoint rights policy required")
    rows = policy["endpoints"]
    if len({r["endpoint"] for r in rows}) != len(rows):
        raise ValueError("duplicate rights endpoint")
    for row in rows:
        declared = row["evidence_level"] in {"UPSTREAM_AND_PUBLISHER_DECLARED", "PUBLISHER_DATA_LICENSE_DECLARED"}
        if row["training_allowed"] != declared or (declared and row["declared_data_license"] != "CC-BY-4.0"):
            raise ValueError("permission must match reviewed explicit data declaration")
    for evidence in policy["evidence"]:
        file = (WORKSPACE / evidence["path"]).resolve()
        if not file.is_relative_to(WORKSPACE / "artifacts") or sha256_file(file) != evidence["sha256"]:
            raise ValueError("rights evidence missing or changed; refresh reviewed snapshot")
    return policy


def discover(value, *, root=None, known=None):
    """Follow bounded JSON metadata only; never open tables, weights or label payloads."""
    root = WORKSPACE if root is None else Path(root)
    known = set(known or [])
    endpoints, digests, visited = set(), set(), set()

    def path_metadata(text, depth):
        path = (root / text).resolve()
        if not any(path.is_relative_to((root / area).resolve()) for area in ["configs", "artifacts", "data"]):
            return
        if path.is_file() and path.suffix == ".json":
            candidates = [path]
        elif path.is_dir():
            candidates = [path / n for n in ["report.json", "manifest.json", "bundle.json", "source.lock.json"]]
        elif path.suffix in {".parquet", ".csv", ".jsonl", ".npz", ".pt"}:
            candidates = [path.parent / "manifest.json"]
        else:
            return
        for file in candidates:
            if not file.is_file() or file in visited:
                continue
            if len(visited) >= 100 or file.stat().st_size > 4_000_000:
                raise ValueError("rights metadata graph exceeds bound; explicit review required")
            visited.add(file)
            digests.add(sha256_file(file))
            walk(read_json(file), depth + 1)

    def walk(item, depth=0, follow=True):
        if depth > 30:
            raise ValueError("rights metadata nesting exceeds bound")
        if isinstance(item, dict):
            if item.get("adapter") == "tdc":
                endpoints.add(item.get("endpoint") or str(item.get("id", "tdc.UNKNOWN")).removeprefix("tdc."))
            for key, child in item.items():
                walk(child, depth + 1, key in LINK_KEYS)
        elif isinstance(item, list):
            for child in item:
                walk(child, depth + 1, follow)
        elif isinstance(item, str):
            if item in known:
                endpoints.add(item)
            if re.fullmatch(r"tdc\.[a-z0-9_]+", item):
                endpoints.add(item[4:])
            if follow:
                path_metadata(item, depth)

    walk(value)
    return endpoints, digests


def check(metadata, *, policy_path=POLICY, require_binding=True):
    # Discovery also works before reading policy evidence: unrelated RNA/protein work is unaffected.
    policy_header = read_json(policy_path)
    endpoints, digests = discover(metadata, known=[r["endpoint"] for r in policy_header["endpoints"]])
    if not endpoints:
        return dict(status="NOT_TDC", endpoints=[], automatic_publication=False)
    policy = load_policy(policy_path)
    rows = {r["endpoint"]: r for r in policy["endpoints"]}
    for endpoint in sorted(endpoints):
        row = rows.get(endpoint)
        if row is None or not row["training_allowed"]:
            raise ValueError(f"TDC rights review required for {endpoint}; LOCAL_USE is not a license grant")
        if require_binding and not digests.intersection(row["metadata_bindings"]):
            raise ValueError(f"reviewed dataset metadata binding required for {endpoint}")
    return dict(status="ALLOWED_BY_REVIEWED_DECLARED_TERMS", endpoints=sorted(endpoints),
                policy_sha256=sha256_file(policy_path), automatic_publication=False,
                scope="operational source review,not a legal warranty or security sandbox")


def preflight(operation, parameters):
    if operation not in FIT_OPERATIONS:
        return None
    return check(parameters)


def audit(out, *, policy_path=POLICY):
    policy = load_policy(policy_path)
    out = cache_destination(out, "artifacts")
    rows = policy["endpoints"]
    result = dict(schema="minimol_tdc_rights_audit_v1", policy_sha256=sha256_file(policy_path),
                  endpoints=rows, counts=dict(total=len(rows), training_allowed=sum(r["training_allowed"] for r in rows),
                  training_review_required=sum(not r["training_allowed"] for r in rows),
                  evidence_levels=dict(Counter(r["evidence_level"] for r in rows))),
                  local_use_is_license_grant=False, all_sources_cleared=False,
                  automatic_publication=False, code_sha256=sha256_file(__file__),
                  scope="Declared source terms review;no conclusion of past infringement or universal weight-license clearance")
    write_json(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("audit")
    summary.add_argument("--out", required=True)
    verify = commands.add_parser("check")
    verify.add_argument("config")
    verify.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.out)
    else:
        result = check(read_json(args.config))
        write_json(cache_destination(args.out, "artifacts"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
