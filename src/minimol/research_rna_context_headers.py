"""Bounded author-archive header review;no table extraction or numeric outcome decoding."""

import argparse
import zipfile

import requests

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_source import RangeReader, entries
from minimol.tracking import sha256_file

URL = "https://zenodo.org/api/records/11398662/files/Source%20Data.zip/content"
SIZE = 76616847
MEMBERS = ["Source Data/Fig 1C.csv", "Source Data/Fig 1E.csv", "Source Data/Fig S1.csv"]


class ShortSession(requests.Session):
    def get(self, url, **kwargs):
        kwargs["timeout"] = (5, 8)
        return super().get(url, **kwargs)


class HeaderReader(RangeReader):
    def __init__(self, tail, session=None):
        if len(tail) != 65536:
            raise ValueError("pinned65536byte central-directory cache required")
        super().__init__(URL, SIZE, 40000, session=session or ShortSession())
        self.tail = tail
        self.cached_reads = 0

    def read(self, n=-1):
        n = min(self.size - self.position, self.size - self.position if n is None or n < 0 else n)
        start = self.size - len(self.tail)
        if self.position >= start:
            offset = self.position - start
            data = self.tail[offset : offset + n]
            self.position += len(data)
            self.cached_reads += len(data)
            return data
        return super().read(n)


def failure_type(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (requests.Timeout, TimeoutError)):
            return "NETWORK_TIMEOUT"
        error = error.__context__ or error.__cause__
    return "HEADER_FETCH_FAILED"


def review(config, out):
    c = read_json(config)
    if (
        c["schema"] != "minimol_rna_context_header_protocol_v1"
        or c["members"] != MEMBERS
        or c["transfer_budget"] != 40000
    ):
        raise ValueError("fixed metadata-only member allowlist required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("context-review dependency changed")
    metadata = read_json(WORKSPACE / c["metadata"])
    if metadata["id"] != 11398662 or metadata["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("author CC-BY data record required")
    remote = metadata["files"][0]
    if (
        remote["key"] != "Source Data.zip"
        or remote["size"] != SIZE
        or remote["checksum"] != "md5:53b4291602b7bc0f4d04a7c017e1ab95"
    ):
        raise ValueError("pinned publisher archive identity required")
    reader = HeaderReader((WORKSPACE / c["tail"]).read_bytes())
    headers = {}
    failure = None
    try:
        with zipfile.ZipFile(reader) as z:
            entries(z)
            for name in MEMBERS:
                info = z.getinfo(name)
                if (
                    info.flag_bits & 1
                    or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                    or info.file_size > 101_000_000
                ):
                    raise ValueError("bounded plain source CSV header required")
                # Only first header line;partial compressed members have NO verified CRC.
                with z.open(name) as stream:
                    line = stream.readline(4097)
                if len(line) > 4096 or not line.endswith((b"\n", b"\r")):
                    raise ValueError("bounded complete CSV header required")
                headers[name] = line.decode("utf-8-sig").strip()
    except (OSError, ValueError, requests.RequestException, zipfile.BadZipFile) as error:
        failure = failure_type(error)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    result = dict(
        schema="minimol_rna_context_header_review_v1",
        status="HEADERS_ACQUIRED_SCHEMA_REVIEW_REQUIRED"
        if len(headers) == len(MEMBERS)
        else "INCOMPLETE_NO_TRAINING_DATA",
        failure=failure,
        headers=headers,
        http_bytes=reader.transferred,
        cached_directory_bytes=reader.cached_reads,
        ranges=reader.receipts,
        raw_or_label_table_written=False,
        outcomes_numerically_decoded=False,
        partial_member_crc_verified=False,
        archive_full_md5_verified=False,
        training_allowed_by_this_receipt=False,
        fit_started=False,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    review(args.config, args.out)


if __name__ == "__main__":
    main()
