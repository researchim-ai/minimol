"""Bounded acquisition of only pinned ProteinGym shards containing selected GFP assays."""

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from minimol.agent_rna import sha

ROOT = Path("data/raw/protein_multitask_v1")


def acquire(entry):
    out = ROOT / "parts" / Path(entry["path"]).name
    expected = entry["lfs"]["oid"]
    if out.exists():
        if out.stat().st_size != entry["size"] or sha(out) != expected:
            raise ValueError("existing raw source mismatch")
        return dict(
            path=str(out), sha256=expected, bytes=entry["size"], url=entry["url"], cached=True
        )
    tick = time.monotonic()
    digest = hashlib.sha256()
    size = 0
    partial = out.with_suffix(".partial")
    with urllib.request.urlopen(entry["url"], timeout=30) as response, partial.open("xb") as stream:
        while block := response.read(1024 * 1024):
            size += len(block)
            if size > entry["size"] or time.monotonic() - tick > 180:
                raise ValueError("download byte/time budget exceeded")
            digest.update(block)
            stream.write(block)
    if size != entry["size"] or digest.hexdigest() != expected:
        raise ValueError("source content identity mismatch")
    partial.rename(out)
    return dict(path=str(out), sha256=expected, bytes=size, url=entry["url"], cached=False)


if __name__ == "__main__":
    plan = json.loads((ROOT / "shard_selection.json").read_text())
    selected = [r for r in plan["results"] if r["selected_ids"]]
    if not selected or sum(r["size"] for r in selected) > 120_000_000:
        raise ValueError("missing plan or bounded source budget exceeded")
    (ROOT / "parts").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(acquire, selected))
    (ROOT / "downloads.json").write_text(
        json.dumps(
            dict(
                files=receipts,
                protocol_sha256=sha("configs/research/fluoro_transfer_v1.json"),
                runner_sha256=sha(__file__),
            ),
            indent=2,
        )
    )
    print([(r["path"], r["bytes"]) for r in receipts])
