"""Allowlisted local inference preview; no raw data, publication or implicit release claims."""

import argparse
import json
import re
import shutil
from pathlib import Path

from minimol import b3db_inference, gb1_rank_inference, solv_inference
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

LOADERS = {"solv": solv_inference.load, "bbb": b3db_inference.load, "gb1": gb1_rank_inference.load}


def build(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_release_preview_config_v2":
        raise ValueError("pinned local release-preview config required")
    if set(c["assessments"]) != set(LOADERS):
        raise ValueError("three scoped expert assessments required")
    evidence, prepared, ids = {}, [], set()
    for domain, pin in c["assessments"].items():
        path = (WORKSPACE / pin["path"]).resolve()
        if not path.is_relative_to((WORKSPACE / "artifacts").resolve()) or sha256_file(path) != pin["sha256"]:
            raise ValueError("assessment pin changed")
        report = read_json(path)
        expected = {"solv": "minimol_solv_assessment_v1", "bbb": "minimol_b3db_assessment_v1",
                    "gb1": "minimol_gb1_rank_assessment_v1"}
        if report.get("schema") != expected[domain]:
            raise ValueError("matched expert assessment schema required")
        evidence[domain] = dict(status=report["status"], sha256=pin["sha256"],
                                claim="archived/consumed cohort only;not independent/SOTA")
    for item in c["bundles"]:
        name, domain = item["id"], item["expert"]
        if domain not in LOADERS or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", name) or name in ids:
            raise ValueError("unique safe bundle id and supported expert required")
        ids.add(name)
        root = (WORKSPACE / item["path"]).resolve()
        if not root.is_relative_to((WORKSPACE / "artifacts").resolve()) or sha256_file(root / "report.json") != item["sha256"]:
            raise ValueError("source inference manifest changed")
        report = LOADERS[domain](root)[0]
        names = set(report["files"]) | {"report.json"}
        if {p.name for p in root.iterdir()} != names:
            raise ValueError("extra source files are not inference payload")
        for name in names:
            if Path(name).name != name or Path(name).suffix not in {".pt", ".npz", ".json"}:
                raise ValueError("only inference tensors,numeric normalization and JSON allowed")
            file = root / name
            if file.is_symlink() or not file.is_file() or file.stat().st_size > 32_000_000:
                raise ValueError("ordinary bounded inference files required")
        prepared.append((item, root, report, names))
    if {item[0]["expert"] for item in prepared} != set(LOADERS):
        raise ValueError("preview must include all three scoped experts")
    docs = []
    for item in c["documents"]:
        path = (WORKSPACE / item["path"]).resolve()
        if (not any(path.is_relative_to((WORKSPACE / area).resolve()) for area in ["docs", "LICENSES"])
                or path.suffix != ".md" or path.is_symlink() or sha256_file(path) != item["sha256"]):
            raise ValueError("only pinned repository model/attribution Markdown documents allowed")
        destination = "documentation/" + path.name
        if destination in {d[2] for d in docs}:
            raise ValueError("duplicate document destination")
        docs.append((item, path, destination))
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    entries = []
    for item, root, report, names in prepared:
        relative = "models/" + item["id"]
        folder = out / relative
        folder.mkdir(parents=True)
        for name in names:
            shutil.copyfile(root / name, folder / name)
        entries.append(dict(id=item["id"], expert=item["expert"], directory=relative,
                            parameters=report["parameters"], scientific_status=evidence[item["expert"]]["status"],
                            source_bundle_sha256=item["sha256"], payload_bytes=sum((folder / n).stat().st_size for n in names)))
    for _, path, destination in docs:
        target = out / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    write_json(out / "scientific_evidence.json", evidence)
    report = dict(schema="minimol_release_preview_v2", status="LOCAL_REVIEW_PREVIEW_NOT_PUBLIC_RELEASE",
                  entries=entries, expert_count=3, configuration_count=len(entries),
                  scientific_claims=evidence, raw_data_included=False, training_rows_included=False,
                  runtime_vendored=False, runtime="installed pinned Minimol and dependencies required",
                  model_weight_license_selected=False, automatic_publication=False,
                  limitation="weight license/distribution review remains separate;Solv/GB1 archive gains only,BBB gain unconfirmed",
                  builder_sha256=sha256_file(__file__), config_sha256=sha256_file(config_path),
                  files={str(p.relative_to(out)): sha256_file(p) for p in out.rglob("*") if p.is_file()})
    write_json(out / "manifest.json", report)
    return report


def verify(run):
    root = Path(run).resolve()
    report = read_json(root / "manifest.json")
    if report.get("schema") != "minimol_release_preview_v2" or report["automatic_publication"] is not False:
        raise ValueError("local preview manifest required")
    if report["builder_sha256"] != sha256_file(__file__):
        raise ValueError("preview builder changed")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("no file or directory symlinks allowed in preview")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual != set(report["files"]) | {"manifest.json"}:
        raise ValueError("unexpected/missing preview files")
    for relative, digest in report["files"].items():
        path = Path(relative)
        file = (root / path).resolve()
        if path.is_absolute() or ".." in path.parts or not file.is_relative_to(root) or (root / path).is_symlink():
            raise ValueError("local ordinary preview files required")
        if sha256_file(file) != digest:
            raise ValueError("preview payload changed")
    for item in report["entries"]:
        path = Path(item["directory"])
        if path.parts != ("models", item["id"]) or item["expert"] not in LOADERS:
            raise ValueError("fixed preview model directory required")
        model = LOADERS[item["expert"]](root / path)[0]
        if model["parameters"] != item["parameters"] or sha256_file(root / path / "report.json") != item["source_bundle_sha256"]:
            raise ValueError("preview model identity changed")
    return dict(status="VERIFIED_LOCAL_PREVIEW", configurations=len(report["entries"]),
                files=len(report["files"]), raw_data_included=False, publication=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("build")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p = commands.add_parser("verify")
    p.add_argument("run")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.config, args.out) if args.command == "build" else verify(args.run), indent=2))


if __name__ == "__main__":
    main()
