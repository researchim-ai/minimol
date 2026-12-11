"""Bounded pinned MegaScale acquisition; no data interpretation or label selection."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import requests

CONFIG = Path("configs/data/megascale_expansion_v1.json")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024**2), b""):
            h.update(part)
    return h.hexdigest()


def acquire(asset):
    out = Path(asset["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if out.stat().st_size != asset["bytes"] or sha(out) != asset["sha256"]:
            raise ValueError("existing MegaScale payload changed")
        return dict(path=str(out), sha256=asset["sha256"], bytes=asset["bytes"], cached=True)
    if (
        asset["bytes"] > 240_000_000
        or shutil.disk_usage(out.parent).free < asset["bytes"] + 512 * 1024**2
    ):
        raise ValueError("byte or free-space budget exceeded")
    temporary = out.with_suffix(".partial")
    size = 0
    digest = hashlib.sha256()
    tick = time.monotonic()
    last = 0
    with requests.get(asset["download_url"], stream=True, timeout=(30, 30)) as response:
        response.raise_for_status()
        with temporary.open("xb") as stream:
            for block in response.iter_content(1024**2):
                if not block:
                    continue
                size += len(block)
                if size > asset["bytes"] or time.monotonic() - tick > 600:
                    raise ValueError("download byte/time budget exceeded")
                digest.update(block)
                stream.write(block)
                if size - last >= 16 * 1024**2:
                    print(
                        json.dumps(dict(downloaded_bytes=size, expected_bytes=asset["bytes"])),
                        flush=True,
                    )
                    last = size
    if size != asset["bytes"] or digest.hexdigest() != asset["sha256"]:
        raise ValueError("downloaded size/SHA256 differs from pinned public source")
    temporary.rename(out)
    return dict(path=str(out), sha256=digest.hexdigest(), bytes=size, cached=False)


def main():
    c = json.loads(CONFIG.read_text())
    assets = c["sources"][0]["assets"]
    if len(assets) != 1:
        raise ValueError("exactly one curated source required")
    files = [acquire(asset) for asset in assets]
    receipt = Path("data/raw/megascale_expansion_v1/downloads.json")
    result = dict(manifest_sha256=sha(CONFIG), runner_sha256=sha(__file__), files=files)
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["manifest_sha256"] != result["manifest_sha256"] or [
            (v["path"], v["sha256"]) for v in old["files"]
        ] != [(v["path"], v["sha256"]) for v in files]:
            raise ValueError("existing source receipt differs")
    else:
        with receipt.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps(dict(status="VERIFIED_SOURCE", files=files)), flush=True)


if __name__ == "__main__":
    main()
