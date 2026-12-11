"""Explicit dataset locations and recorded terms, with checksummed direct-file retrieval."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path

MANIFEST = "configs/data/access_v3.json"


def location(root, name):
    rel = Path(name)
    path = root / rel
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or rel.parts[:1] not in {("data",), ("artifacts",)}
        or not path.resolve().is_relative_to(root)
        or any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root))
    ):
        raise ValueError("dataset path must stay in the local data/artifacts cache")
    return path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(root, manifest=MANIFEST):
    root = Path(root).resolve()
    p = Path(manifest)
    m = json.loads((p if p.is_absolute() else root / p).read_text())
    if m["schema"] != "minimol_data_access_v1":
        raise ValueError("unsupported data index")
    sources = m["sources"]
    if len({s["id"] for s in sources}) != len(sources):
        raise ValueError("duplicate source IDs")
    for s in sources:
        if not s["source_url"].startswith("https://") or not s["terms"]["license"]:
            raise ValueError("source URL and recorded terms required")
        if len({a["key"] for a in s["assets"]}) != len(s["assets"]):
            raise ValueError("duplicate asset keys")
        for a in s["assets"]:
            location(root, a["path"])
            if "sha256" in a and not re.fullmatch(r"[0-9a-f]{64}", a["sha256"]):
                raise ValueError("invalid asset checksum")
            if "download_url" in a and (
                not a["download_url"].startswith("https://") or "sha256" not in a
            ):
                raise ValueError("downloads need an exact HTTPS URL and SHA256")
    return {s["id"]: s for s in sources}


def describe(root, source, verify=False):
    assets = []
    for a in source["assets"]:
        p = location(root, a["path"])
        state = "MISSING"
        if p.is_file():
            state = "PRESENT"
            if verify:
                state = (
                    ("MATCH" if sha(p) == a["sha256"] else "MISMATCH")
                    if "sha256" in a
                    else "UNPINNED"
                )
        assets.append(dict(a, absolute_path=str(p), state=state))
    data = [a for a in assets if a["role"] != "metadata"]
    available = [a for a in data if a["state"] in {"PRESENT", "MATCH"}]
    return dict(
        source,
        assets=assets,
        local_data_available=bool(available),
        local_data_files=len(available),
        metadata_only=not data,
    )


def fetch(root, source, key):
    matches = [a for a in source["assets"] if a["key"] == key]
    if len(matches) != 1:
        raise ValueError("unknown asset key; use show to list file keys")
    a = matches[0]
    if not a.get("download_url") or not a.get("sha256"):
        raise ValueError(
            "this asset has no direct download; its path and source are listed by show"
        )
    p = location(root, a["path"])
    if p.exists():
        if not p.is_file() or sha(p) != a["sha256"]:
            raise ValueError("preserve existing file: checksum differs")
        return dict(status="CACHED", path=str(p), sha256=a["sha256"])
    p.parent.mkdir(parents=True, exist_ok=True)
    location(root, a["path"])
    temp = None
    try:
        h = hashlib.sha256()
        size = 0
        limit = a.get("bytes", 1024 * 1024 * 1024)
        with tempfile.NamedTemporaryFile(
            dir=p.parent, prefix=".minimol-download-", delete=False
        ) as f:
            temp = Path(f.name)
            request = urllib.request.Request(
                a["download_url"], headers={"User-Agent": "Minimol-data/0.1"}
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("download must remain HTTPS")
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > limit:
                        raise ValueError("download exceeds recorded size or 1GiB limit")
                    h.update(block)
                    f.write(block)
        if h.hexdigest() != a["sha256"] or ("bytes" in a and size != a["bytes"]):
            raise ValueError("download checksum/size mismatch; destination not written")
        os.link(temp, p)  # Atomic, exclusive: concurrent runs cannot replace a destination.
        return dict(status="DOWNLOADED", path=str(p), sha256=a["sha256"], bytes=size)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".", help="repository/cache root (default: current directory)")
    p.add_argument("--manifest", default=MANIFEST)
    sub = p.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument(
        "--available", action="store_true", help="only sources with actual local data files"
    )
    for name in ["show", "verify"]:
        item = sub.add_parser(name)
        item.add_argument("source")
    download = sub.add_parser("fetch")
    download.add_argument("source")
    download.add_argument("--asset", required=True)
    args = p.parse_args(argv)
    try:
        root = Path(args.root).resolve()
        sources = load(root, args.manifest)
        if args.command == "list":
            rows = [describe(root, s) for s in sources.values()]
            result = [
                dict(
                    id=s["id"],
                    domain=s["domain"],
                    license=s["terms"]["license"],
                    local_data_available=s["local_data_available"],
                    paths=[a["path"] for a in s["assets"] if a["role"] != "metadata"],
                    source_url=s["source_url"],
                )
                for s in rows
                if not args.available or s["local_data_available"]
            ]
        else:
            if args.source not in sources:
                raise ValueError("unknown source ID")
            source = sources[args.source]
            result = (
                fetch(root, source, args.asset)
                if args.command == "fetch"
                else describe(root, source, args.command == "verify")
            )
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command == "verify" and any(
            a["state"] in {"MISMATCH", "MISSING", "UNPINNED"} for a in result["assets"]
        ):
            return 1
        return 0
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
