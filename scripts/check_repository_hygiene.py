#!/usr/bin/env python3
"""Offline Git publication guard. Reports locations/rules, never matched secrets.

Checks actual index blobs as well as worktree candidates. --history additionally
checks every reachable local commit tree. This is a conservative heuristic, not
proof that data licensing or every possible secret is cleared for publication.
"""

import argparse
import fnmatch
import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath

MAX_BYTES = 5 * 1024 * 1024
PRIVATE_ROOTS = {
    "data",
    "artifacts",
    "results",
    "models",
    "checkpoints",
    "runs",
    "wandb",
    "mlruns",
    "lightning_logs",
    ".aws",
    ".ssh",
    ".codex",
    ".agents",
    ".venv",
    "venv",
    ".vscode",
    ".idea",
}
BINARY_PATTERNS = (
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.safetensors",
    "*.onnx",
    "*.h5",
    "*.hdf5",
    "*.pkl",
    "*.pickle",
    "*.joblib",
    "*.bin",
    "*.parquet",
    "*.arrow",
    "*.feather",
    "*.npy",
    "*.npz",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.csv.gz",
    "*.fastq",
    "*.fastq.gz",
    "*.fq",
    "*.fq.gz",
    "*.bam",
    "*.cram",
    "*.ses",
    "*.sqlite",
    "*.sqlite3",
    "*.sqlite-journal",
    "*.sqlite-wal",
    "*.sqlite-shm",
    "*.db-wal",
    "*.db-shm",
    "*.db",
    "*.db-journal",
    "*.csv",
    "*.tsv",
    "*.jsonl",
    "*.sdf",
    "*.fasta",
    "*.fa",
    "*.fna",
    "*.gz",
    "*.bz2",
    "*.xz",
    "*.7z",
    "*.tflite",
)
TEMPLATES = {".env.example", ".env.sample", ".env.template"}
SECRET_PATTERNS = {
    "private_key": re.compile(
        rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    ),
    "github_token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    "huggingface_token": re.compile(rb"\bhf_[A-Za-z0-9]{30,}\b"),
    "openai_token": re.compile(rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b"),
    "aws_access_key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "aws_secret_assignment": re.compile(
        rb"(?i)aws_secret_access_key[\s\x22\x27]*[:=][\s\x22\x27]*[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+])"
    ),
    "slack_token": re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def path_issues(name):
    path = PurePosixPath(name)
    base = path.name.lower()
    issues = []
    if path.parts[0] in PRIVATE_ROOTS or any(
        part in {".aws", ".ssh", ".codex", ".agents", ".venv"} for part in path.parts
    ):
        issues.append("private_or_generated_root")
    if "__pycache__" in path.parts or any(
        p in {".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"} for p in path.parts
    ):
        issues.append("cache_directory")
    if (
        (base == ".env" or base.startswith(".env."))
        and base not in TEMPLATES
        or base in {".envrc", ".pypirc", "credentials.json"}
        or fnmatch.fnmatch(base, "service-account*.json")
        or any(
            fnmatch.fnmatch(base, pattern)
            for pattern in ["*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*"]
        )
    ):
        issues.append("credential_or_local_environment_path")
    if name != "LICENSES/data_registry.csv" and any(
        fnmatch.fnmatch(base, pattern) for pattern in BINARY_PATTERNS
    ):
        issues.append("generated_payload_or_local_database")
    if base.endswith((".log", ".pyc", ".pyo")):
        issues.append("log_or_bytecode")
    return issues


def content_issues(content):
    return [rule for rule, pattern in SECRET_PATTERNS.items() if pattern.search(content)]


def audit(root, *, tracked_only=False, history=False):
    root = Path(root).resolve()
    findings, counts = [], dict(index=0, worktree=0, history_commits=0, history_entries=0)

    def record(scope, name, rules, **metadata):
        safe_name = os.fsencode(name)
        for pattern in SECRET_PATTERNS.values():
            safe_name = pattern.sub(b"[REDACTED]", safe_name)
        for rule in rules:
            findings.append(dict(scope=scope, path=os.fsdecode(safe_name), rule=rule, **metadata))

    def blob(scope, name, oid, mode):
        rules = path_issues(name)
        if mode not in {"100644", "100755"}:
            rules.append("symlink_submodule_or_unmerged_entry")
            record(scope, name, rules)
            return
        size = int(git(root, "cat-file", "-s", oid))
        if size > MAX_BYTES:
            rules.append("file_exceeds_5MiB")
        else:
            rules.extend(content_issues(git(root, "cat-file", "blob", oid)))
        record(scope, name, rules)

    entries = git(root, "ls-files", "--stage", "-z").split(b"\0")
    tracked = set()
    for entry in filter(None, entries):
        metadata, name = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode().split()
        name = os.fsdecode(name)
        tracked.add(name)
        counts["index"] += 1
        if stage != "0":
            record("index", name, ["unmerged_index_entry"])
        else:
            blob("index", name, oid, mode)
    candidates = tracked.copy()
    if not tracked_only:
        candidates.update(
            os.fsdecode(p)
            for p in git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
            if p
        )
    for name in sorted(candidates):
        path = root / name
        if not path.exists() and not path.is_symlink():
            continue  # Tracked deletion: the index version was still checked above.
        counts["worktree"] += 1
        rules = path_issues(name)
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            rules.append("symlink_or_path_escape")
        elif not path.is_file():
            rules.append("non_regular_candidate")
        elif path.stat().st_size > MAX_BYTES:
            rules.append("file_exceeds_5MiB")
        else:
            rules.extend(content_issues(path.read_bytes()))
        record("worktree", name, rules)
    if history:
        seen = set()
        for commit in git(root, "rev-list", "--all").decode().splitlines():
            counts["history_commits"] += 1
            for entry in filter(None, git(root, "ls-tree", "-r", "-z", commit).split(b"\0")):
                metadata, name = entry.split(b"\t", 1)
                mode, kind, oid = metadata.decode().split()
                name = os.fsdecode(name)
                if (name, oid, mode) in seen:
                    continue
                seen.add((name, oid, mode))
                counts["history_entries"] += 1
                if kind != "blob":
                    record("history", name, ["submodule_entry"], commit=commit)
                else:
                    blob("history", name, oid, mode)
    return dict(
        schema="minimol_repository_hygiene_v1",
        status="FAIL" if findings else "PASS",
        counts=counts,
        findings=findings,
        checked_history=history,
        secret_values_in_report=False,
        scope="local reachable refs,index blobs and selected worktree candidates;heuristic checks",
        limitations="Does not inspect remote-only/deleted refs, all secret formats or legal rights",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--tracked-only", action="store_true", help="CI mode; omit untracked candidates"
    )
    parser.add_argument(
        "--history", action="store_true", help="Also inspect all reachable local commit trees"
    )
    args = parser.parse_args(argv)
    try:
        report = audit(args.root, tracked_only=args.tracked_only, history=args.history)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        # Do not echo subprocess arguments/output or file contents in diagnostics.
        parser.exit(2, f"repository-hygiene: audit failed ({type(error).__name__})\n")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
