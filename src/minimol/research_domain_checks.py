"""Typed verification/assessment adapters for the frozen protein and CDS backends."""

import argparse
import json

from minimol.hub.core import read_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def assess(config, out, kind):
    p = read_json(config)
    if p.get("schema") != f"minimol_{kind}_assessment_request_v1":
        raise ValueError("versioned assessment collection required")
    paths = []
    for item in p["runs"]:
        path = workspace_path(item["path"], "artifacts")
        if sha256_file(path / "report.json") != item["report_sha256"]:
            raise ValueError("collection member changed")
        paths.append(str(path))
    protocol = workspace_path(p["protocol"]["path"], "configs")
    if sha256_file(protocol) != p["protocol"]["sha256"]:
        raise ValueError("assessment protocol changed")
    control = workspace_path(p["control"]["path"], "artifacts")
    if sha256_file(control / "report.json") != p["control"]["report_sha256"]:
        raise ValueError("assessment control changed")
    if kind == "gb1":
        from minimol.research_gb1 import evaluate
    else:
        from minimol.research_cds_reference import evaluate
    return evaluate(protocol, paths, control, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["gb1-assess", "cds-assess"]:
        child = sub.add_parser(name)
        child.add_argument("config")
        child.add_argument("--out", required=True)
    for name in ["cds-verify", "cds-data"]:
        child = sub.add_parser(name)
        child.add_argument("run")
    args = p.parse_args(argv)
    try:
        if args.command.endswith("assess"):
            result = assess(args.config, args.out, args.command.split("-")[0])
        elif args.command == "cds-verify":
            from minimol.research_cds_reference import runtime

            _, r = runtime(args.run)
            result = dict(status="VERIFIED_REAL_CDS_MODEL", parameters=r["parameters"])
        else:
            from minimol.research_cds_data import load

            _, r = load(args.run)
            result = dict(status="VERIFIED_REAL_CDS_DATA", counts=r["counts"], teacher_used=False)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError) as error:
        p.exit(2, f"domain-checks: {error}\n")


if __name__ == "__main__":
    main()
