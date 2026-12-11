"""Acquire only two metadata-selected publisher TRAIN shards with bounded downloads."""

import hashlib
import json
import urllib.request
from pathlib import Path


def acquire(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = json.loads(Path("configs/data/gene_multigenus_v2.json").read_text())["sources"]
    receipt = []
    for entry in candidates:
        path = out / Path(entry["path"]).name
        if path.exists():
            raise ValueError("refuse to overwrite existing source")
        url = entry["url"]
        digest, size = hashlib.sha256(), 0
        temp = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=60) as response, temp.open("xb") as handle:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > entry["bytes"]:
                    raise ValueError("source exceeds recorded byte budget")
                handle.write(block)
                digest.update(block)
        if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError("source bytes differ from pinned snapshot")
        temp.rename(path)
        receipt.append(
            dict(
                path=str(path),
                url=url,
                sha256=digest.hexdigest(),
                bytes=size,
                upstream_xet=entry["upstream_xet"],
                taxonomy=entry["taxonomy"],
                upstream_split="train",
            )
        )
        (out / "download.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt[-1]), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    acquire(parser.parse_args().out)
