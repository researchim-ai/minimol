"""Download only designated TRAIN candidates; reserved source groups stay metadata-only."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from minimol.carbon_training_data import write


def acquire(entry, out):
    path = out / Path(entry["path"]).name
    partial = path.with_suffix(".partial")
    if path.exists() or partial.exists():
        raise ValueError("refuse to overwrite source or partial download")
    digest, size, tick = hashlib.sha256(), 0, time.monotonic()
    with urllib.request.urlopen(entry["url"], timeout=30) as response, partial.open("xb") as handle:
        while block := response.read(1024**2):
            size += len(block)
            if size > entry["size"] or time.monotonic() - tick > 180:
                raise ValueError("source byte/time budget exceeded")
            digest.update(block)
            handle.write(block)
    if size != entry["size"]:
        raise ValueError("source size changed")
    partial.rename(path)
    return dict(
        path=str(path),
        url=entry["url"],
        bytes=size,
        sha256=digest.hexdigest(),
        upstream_xet=entry["xetHash"],
        taxonomy=entry["taxonomy"],
        role="train_candidate",
        upstream_split="train",
    )


def run(out):
    p = json.loads(Path("configs/data/gene_expansion_v4.json").read_text())
    sources = [x for x in p["results"] if x.get("role") == "train_candidate"]
    if len(sources) != 4 or sum(x["size"] for x in sources) > 1300000000:
        raise ValueError("four TRAIN-only sources within1.3GB required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda x: acquire(x, out), sources))
    write(out / "download.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    run(parser.parse_args().out)
