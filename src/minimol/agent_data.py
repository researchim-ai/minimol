"""Structured dataset-index artifacts for research agents; source terms are already recorded."""

import argparse
import json
from pathlib import Path

from minimol import data_access


def perform(action, *, root, source=None, asset=None):
    root = Path(root).resolve()
    sources = data_access.load(root)
    manifest = root / data_access.MANIFEST
    result = dict(
        schema="minimol_agent_data_result_v1",
        action=action,
        manifest_sha256=data_access.sha(manifest),
        numerical_targets_decoded=False,
    )
    if action in {"index", "available"}:
        rows = [data_access.describe(root, s) for s in sources.values()]
        if action == "available":
            rows = [r for r in rows if r["local_data_available"]]
        result.update(status="PASS", sources=rows, count=len(rows))
    elif action in {"show", "verify", "fetch"}:
        if source not in sources:
            raise ValueError("unknown source ID; use dataset.index")
        if action == "fetch":
            if not asset:
                raise ValueError("explicit asset key required")
            payload = data_access.fetch(root, sources[source], asset)
            status = "PASS"
        else:
            payload = data_access.describe(root, sources[source], action == "verify")
            incomplete = (
                payload["metadata_only"]
                or not payload["local_data_available"]
                or any(a["state"] in {"MISSING", "MISMATCH", "UNPINNED"} for a in payload["assets"])
            )
            status = "INCOMPLETE" if action == "verify" and incomplete else "PASS"
        result.update(status=status, source_id=source, result=payload)
    else:
        raise ValueError("unsupported dataset action")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["index", "available", "show", "verify", "fetch"])
    p.add_argument("--source")
    p.add_argument("--asset")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists() or out.is_symlink():
        p.error("preserve existing output")
    result = perform(a.action, root=Path.cwd(), source=a.source, asset=a.asset)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
