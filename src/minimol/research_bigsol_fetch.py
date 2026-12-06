"""Agent receipt around immutable BigSol raw-cache acquisition/verification."""

import argparse
import json

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_bigsol_source import fetch, verify
from minimol.tracking import sha256_file


def acquire(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_bigsol_fetch_request_v1":
        raise ValueError("pinned acquisition request required")
    source_config = WORKSPACE / c["source_config"]
    if sha256_file(source_config) != c["source_config_sha256"]:
        raise ValueError("source configuration changed")
    raw = WORKSPACE / c["raw_destination"]
    if raw.exists():
        _, report = verify(raw)
        if report["config"] != read_json(source_config):
            raise ValueError("preserve different existing source cache")
        reused = True
    else:
        report, reused = fetch(source_config, raw), False
    result = dict(schema="minimol_bigsol_acquisition_receipt_v1", status="VERIFIED_SOURCE_CACHE",
                  raw=c["raw_destination"], raw_report_sha256=sha256_file(raw / "report.json"),
                  bytes=sum(f["size"] for f in report["files"]), cache_reused=reused,
                  new_data_files_downloaded=not reused, automatic_publication=False)
    write_json(cache_destination(out,"artifacts"),result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out",required=True)
    args = parser.parse_args(argv)
    print(json.dumps(acquire(args.config,args.out),indent=2))


if __name__ == "__main__":
    main()
