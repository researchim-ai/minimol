"""Scan every exported source file; no Git history or repository metadata is needed."""

import argparse
import json
from pathlib import Path

from check_repository_hygiene import MAX_BYTES, content_issues, path_issues
from stage_release_source_v1 import verify_tree
from verify_release_v2 import sha


def check(source):
    source = Path(source).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    verify_tree(source, manifest)
    findings = []
    for p in source.rglob("*"):
        if p.name == ".git":
            raise ValueError("export contains Git history/metadata")
        if not p.is_file():
            continue
        name = str(p.relative_to(source))
        rules = path_issues(name)
        if p.stat().st_size > MAX_BYTES:
            rules.append("file_exceeds_5MiB")
        else:
            rules.extend(content_issues(p.read_bytes()))
        findings.extend(dict(path=name, rule=r) for r in rules)
    return dict(
        schema="minimol_git_free_source_hygiene_v2",
        status="FAIL" if findings else "PASS",
        git_history_absent=True,
        original_repository_history_checked=False,
        source_manifest_sha256=sha(source / "manifest.json"),
        files=len(manifest["files"]) + 1,
        findings=findings,
        secret_values_in_report=False,
        scope="all exported source files and exact snapshot manifest; not original Git history or universal legal clearance",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = check(a.source)
    with Path(a.out).open("x") as f:
        json.dump(r, f, indent=2)
    print(json.dumps({k: v for k, v in r.items() if k != "findings"}, indent=2))
    return 0 if r["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
