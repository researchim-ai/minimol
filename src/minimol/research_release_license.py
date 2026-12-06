"""Apply the owner's Apache-2.0 decision to pinned own-weight preview configurations."""

import argparse
import json
import shutil
from pathlib import Path

from minimol import research_release_preview_v2 as base
from minimol.hub.core import WORKSPACE, read_json, write_json
from minimol.tracking import sha256_file


def policy_check(policy):
    if policy.get("schema") != "minimol_own_weight_license_policy_v1" or policy["default_license"] != "Apache-2.0":
        raise ValueError("explicit Apache-2.0 own-weight policy required")
    ids = [b["id"] for b in policy["bundles"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("unique licensed bundle identities required")
    for item in policy["bundles"]:
        if not item["tensors"] or any(Path(n).name != n or not n.endswith('.pt') for n in item["tensors"]):
            raise ValueError("only explicit own tensor filenames may be licensed")


def build(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_licensed_preview_config_v1":
        raise ValueError("pinned licensed-preview config required")
    for key in ["base_config", "policy"]:
        if sha256_file(WORKSPACE / c[key]) != c[key + "_sha256"]:
            raise ValueError("preview/policy identity changed")
    policy = read_json(WORKSPACE / c["policy"])
    policy_check(policy)
    files = [("license_file", "license_sha256", "LICENSE"),
             ("notice_file", "notice_sha256", "NOTICE.md"),
             ("source_notices", "source_notices_sha256", "SOURCE_NOTICES.md")]
    for path_key, sha_key, _ in files:
        if sha256_file(WORKSPACE / policy[path_key]) != policy[sha_key]:
            raise ValueError("license/notice content changed")
    config = read_json(WORKSPACE / c["base_config"])
    declared = {b["id"]: b for b in policy["bundles"]}
    if set(declared) != {b["id"] for b in config["bundles"]}:
        raise ValueError("license policy must exactly match reviewed preview configurations")
    for item in config["bundles"]:
        p = declared[item["id"]]
        source = read_json(WORKSPACE / item["path"] / "report.json")
        tensors = {n: h for n, h in source["files"].items() if n.endswith('.pt')}
        if item["sha256"] != p["source_manifest_sha256"] or tensors != p["tensors"]:
            raise ValueError("license must bind exact reviewed source tensors")
    report = base.build(WORKSPACE / c["base_config"], out)
    root = Path(out).resolve()
    for path_key, _, destination in files:
        shutil.copyfile(WORKSPACE / policy[path_key], root / destination)
        for item in report["entries"]:
            shutil.copyfile(WORKSPACE / policy[path_key], root / item["directory"] / destination)
    shutil.copyfile(WORKSPACE / c["policy"], root / "MODEL_WEIGHT_LICENSE_POLICY.json")
    for item in report["entries"]:
        item.update(weight_license="Apache-2.0", license_file=item["directory"] + "/LICENSE",
                    notice_file=item["directory"] + "/NOTICE.md",
                    license_scope="own parameter tensors only;source data/code/baseweight terms remain separate")
    report.update(model_weight_license_selected=True, weight_license="Apache-2.0",
                  license_schema="minimol_licensed_preview_v1", license_builder_sha256=sha256_file(__file__),
                  license_policy_sha256=c["policy_sha256"], license_config_sha256=sha256_file(config_path),
                  limitation="weight license selected;not public upload or blanket source-rights clearance;archive quality claims unchanged")
    report["files"] = {str(p.relative_to(root)): sha256_file(p) for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"}
    write_json(root / "manifest.json", report)
    verify(root)
    return report


def verify(run):
    root = Path(run).resolve()
    result = base.verify(root)
    report = read_json(root / "manifest.json")
    if (report.get("license_schema") != "minimol_licensed_preview_v1" or not report["model_weight_license_selected"]
            or report["weight_license"] != "Apache-2.0" or report["license_builder_sha256"] != sha256_file(__file__)):
        raise ValueError("owner-selected Apache-2.0 license metadata required")
    path = root / "MODEL_WEIGHT_LICENSE_POLICY.json"
    if sha256_file(path) != report["license_policy_sha256"]:
        raise ValueError("embedded weight license policy changed")
    policy = read_json(path)
    policy_check(policy)
    declared = {b["id"]: b for b in policy["bundles"]}
    if set(declared) != {e["id"] for e in report["entries"]}:
        raise ValueError("licensed configurations mismatch")
    for folder in [root] + [root / e["directory"] for e in report["entries"]]:
        for name, sha_key in [("LICENSE", "license_sha256"), ("NOTICE.md", "notice_sha256"),
                              ("SOURCE_NOTICES.md", "source_notices_sha256")]:
            if sha256_file(folder / name) != policy[sha_key]:
                raise ValueError("standard license/source notices changed")
    for item in report["entries"]:
        p = declared[item["id"]]
        folder = root / item["directory"]
        if item["weight_license"] != "Apache-2.0" or item["source_bundle_sha256"] != p["source_manifest_sha256"]:
            raise ValueError("weight license/model identity mismatch")
        source = read_json(folder / "report.json")
        if {n: h for n, h in source["files"].items() if n.endswith('.pt')} != p["tensors"]:
            raise ValueError("licensed tensor set changed")
        for name, digest in p["tensors"].items():
            if sha256_file(folder / name) != digest:
                raise ValueError("licensed tensor bytes changed")
    return result | dict(status="VERIFIED_APACHE2_OWN_WEIGHT_PREVIEW", weight_license="Apache-2.0",
                         tensor_bytes_changed=False, source_terms_changed=False)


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
