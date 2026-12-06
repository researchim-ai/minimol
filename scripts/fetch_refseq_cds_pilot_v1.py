#!/usr/bin/env python3
"""Fetch only four pinned RefSeq FASTA/GFF files for a narrow annotation pilot."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def fetch(config, out):
    p = read_json(config)
    if p.get("schema") != "minimol_refseq_cds_sources_v1" or p["rights"] != "LOCAL_USE":
        raise ValueError("reviewed source manifest required")
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    files = {}
    for source in p["sources"]:
        if not source["manifest_url"].startswith("https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/"):
            raise ValueError("only reviewed public RefSeq assembly directories supported")
        with urllib.request.urlopen(source["manifest_url"], timeout=20) as response:
            body = response.read(100001)
        if len(body) > 100000 or hashlib.sha256(body).hexdigest() != source["manifest_sha256"]:
            raise ValueError("publisher checksum manifest changed")
        entries = {
            line.split()[1].removeprefix("./"): line.split()[0]
            for line in body.decode().splitlines()
            if len(line.split()) == 2
        }
        for item in source["files"]:
            if (
                Path(item["filename"]).name != item["filename"]
                or not item["filename"].endswith(("_genomic.fna.gz", "_genomic.gff.gz"))
                or not 1 <= item["max_bytes"] <= 3000000
            ):
                raise ValueError("bounded basename-only FASTA/GFF files required")
            if entries.get(item["filename"]) != item["md5"] or not item["url"].startswith(
                source["manifest_url"].rsplit("/", 1)[0] + "/"
            ):
                raise ValueError("source checksum/URL mismatch")
            target = out / item["filename"]
            size = 0
            md5 = hashlib.md5(usedforsecurity=False)
            with (
                urllib.request.urlopen(item["url"], timeout=30) as response,
                target.open("xb") as dest,
            ):
                while block := response.read(1 << 20):
                    size += len(block)
                    if size > item["max_bytes"]:
                        raise ValueError("source exceeds byte budget")
                    dest.write(block)
                    md5.update(block)
            if md5.hexdigest() != item["md5"]:
                raise ValueError("downloaded source checksum mismatch")
            files[item["filename"]] = dict(
                sha256=sha256_file(target), bytes=size, assembly=source["assembly"]
            )
    r = dict(
        schema="minimol_refseq_cds_payload_v1",
        config_sha256=sha256_file(config),
        files=files,
        sources=p["sources"],
        rights="LOCAL_USE",
        training=False,
        code_sha256=sha256_file(__file__),
        publication=False,
    )
    write_json(out / "report.json", r)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    print(json.dumps(fetch(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
