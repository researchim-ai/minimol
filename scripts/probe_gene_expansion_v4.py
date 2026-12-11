"""Bounded metadata-only source expansion; do not download DNA or labels."""

import argparse
import hashlib
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


class RangeFile(io.RawIOBase):
    def __init__(self, url, size, budget=2 * 1024**2):
        self.url, self.size, self.budget = url, size, budget
        self.position, self.received = 0, 0
        self.cache = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        bases = {0: 0, 1: self.position, 2: self.size}
        if whence not in bases or bases[whence] + offset < 0:
            raise ValueError("invalid seek")
        self.position = bases[whence] + offset
        return self.position

    def read(self, n=-1):
        start = self.position
        n = max(0, self.size - start) if n < 0 else min(n, max(0, self.size - start))
        if not n:
            return b""
        end = start + n
        for offset, block in self.cache:
            if offset <= start and end <= offset + len(block):
                self.position = end
                return block[start - offset : end - offset]
        if self.received + n > self.budget:
            raise ValueError("metadata byte budget exceeded before HTTP request")
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=20) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{self.size}"
            ):
                raise ValueError("server must honor exact byte range and recorded object size")
            block = response.read(n + 1)
        if len(block) != n:
            raise ValueError("range length mismatch")
        self.received += n
        self.cache.append((start, block))
        self.position = end
        return block


def probe(entry):
    url = (
        "https://huggingface.co/buckets/HuggingFaceBio/Carbon-A-training-data/resolve/"
        + entry["path"]
    )
    try:
        source = RangeFile(url, entry["size"])
        reader = pq.ParquetFile(source)
        taxa, prefixes, rows = set(), set(), 0
        columns = ["record_id", "taxaonomy", "start", "end"]
        for batch in reader.iter_batches(batch_size=1024, columns=columns):
            for row in batch.to_pylist():
                if row["end"] - row["start"] != 98304:
                    raise ValueError("unexpected metadata coordinates")
                taxa.add(tuple(row["taxaonomy"]))
                prefixes.add(row["record_id"].split(".")[0])
                rows += 1
        return dict(
            **entry,
            status="METADATA_ONLY",
            url=url,
            rows=rows,
            taxonomy=sorted(taxa),
            source_prefixes=sorted(prefixes),
            range_bytes=source.received,
            label_columns_read=False,
            sequence_columns_read=False,
        )
    except Exception as error:
        return dict(
            **entry, status="PROBE_FAILED", error_type=type(error).__name__, error=str(error)
        )


def run(out):
    catalog = Path("data/raw/carbon_training_catalog_v1/carbon_a_fungi.json")
    entries = json.loads(catalog.read_text())
    groups = {}
    for entry in entries:
        part = int(re.search(r"part(\d+)", entry["path"])[1])
        if part not in {14, 27, 28, 34}:
            groups.setdefault(part, []).append(entry)
    parts = sorted(groups, key=lambda x: hashlib.sha256(str(x).encode()).digest())[:6]
    chosen = [min(groups[part], key=lambda x: (x["size"], x["path"])) for part in parts]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "selection.json",
        dict(
            catalog_sha256=sha(catalog),
            candidates=chosen,
            selection="six distinct parts by metadata SHA256; smallest file per part; excludes all current parts",
            max_range_bytes_per_source=2 * 1024**2,
            max_workers=3,
            upstream_split="train",
        ),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(probe, chosen))
    old = json.loads(Path("artifacts/gene_multigenus_v2/data/selection.json").read_text())
    genera = {x[-1] for x in old["train_taxonomy"] + old["validation_taxonomy"]}
    prefixes = set()
    for path in [
        Path("artifacts/gene_multigenus_v2/data/train_rows.json"),
        Path("artifacts/gene_warmup_v1/data/validation_rows.json"),
    ]:
        prefixes |= {x["record_id"].split(".")[0] for x in json.loads(path.read_text())}
    accepted = 0
    for result in results:
        if result["status"] != "METADATA_ONLY":
            continue
        new_genera = {x[-1] for x in result["taxonomy"]}
        new_prefixes = set(result["source_prefixes"])
        if genera & new_genera or prefixes & new_prefixes:
            result["role"] = "EXCLUDED_TAXONOMY_OR_PREFIX_OVERLAP"
            continue
        result["role"] = (
            ["reserved_assessment_candidate", "new_development_candidate"][accepted]
            if accepted < 2
            else "train_candidate"
        )
        accepted += 1
        genera |= new_genera
        prefixes |= new_prefixes
    write(
        out / "report.json",
        dict(
            schema="minimol_gene_expansion_metadata_v4",
            status="METADATA_PROBED_NOT_ACQUIRED_OR_TRAINED",
            results=results,
            accepted_disjoint_source_groups=accepted,
            independent_test_ready=False,
            assembly_mapping_known=False,
            homology_audited=False,
            labels_read=False,
            metadata_only=True,
            source_is_carbon_a_training_corpus=True,
            terms="LICENSES/Carbon_Training_Data_v1.md",
            own_weights_license="Apache-2.0",
            caveat="Reserved candidates only; all upstream TRAIN for Carbon-A, no matched-pretraining or strict unseen-assembly claim",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    run(parser.parse_args().out)
