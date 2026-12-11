"""Build a unified, separately attributed release; do not upload or mutate old assets."""

import argparse
import configparser
import gzip
import hashlib
import json
import shutil
import tarfile
import tomllib
import zipfile
from pathlib import Path

from stage_release_source_v1 import verify_tree
from verify_release_v2 import sha, verify

from minimol import agent_rna, cyp_runtime, quickstart

ROOT = Path(__file__).resolve().parents[1]


def archive(root, path, prefix):
    root = Path(root)
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("archive source symlink refused")
    with (
        path.open("xb") as f,
        gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for p in sorted(p for p in root.rglob("*") if p.is_file()):
            info = tar.gettarinfo(str(p), arcname=prefix + "/" + str(p.relative_to(root)))
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with p.open("rb") as source:
                tar.addfile(info, source)


def wheel_matches(wheel, source):
    expected = {
        "minimol/" + str(p.relative_to(source / "src/minimol")): sha(p)
        for p in (source / "src/minimol").rglob("*.py")
    }
    with zipfile.ZipFile(wheel) as z:
        actual = {
            n: hashlib.sha256(z.read(n)).hexdigest()
            for n in z.namelist()
            if n.startswith("minimol/") and n.endswith(".py")
        }
        if actual != expected:
            raise ValueError("wheel Python modules differ from source snapshot")
        entries = [n for n in z.namelist() if n.endswith(".dist-info/entry_points.txt")]
        if len(entries) != 1:
            raise ValueError("one wheel entry-point table required")
        parser = configparser.ConfigParser()
        parser.read_string(z.read(entries[0]).decode())
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    if dict(parser["console_scripts"]) != project["scripts"]:
        raise ValueError("wheel/source entry points differ")
    return len(expected)


def build(config, out):
    c = json.loads(Path(config).read_text())
    if c["schema"] != "minimol_unified_release_build_v2":
        raise ValueError("fixed unified build specification required")
    paths = {k: ROOT / v for k, v in c["paths"].items()}
    for name, digest in c["pins"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("release source/model evidence changed")
    stage = paths["source_stage"]
    source = stage / "source"
    report = json.loads((stage / "report.json").read_text())
    hygiene = json.loads((stage / "source_hygiene.json").read_text())
    if (
        hygiene["status"] != "PASS"
        or not hygiene["git_history_absent"]
        or hygiene["source_manifest_sha256"] != sha(source / "manifest.json")
    ):
        raise ValueError("Git-free source hygiene proof required")
    verify_tree(source, json.loads((source / "manifest.json").read_text()))
    verify_tree(stage / "cyp-data", json.loads((stage / "cyp-data/manifest.json").read_text()))
    if (
        sha(stage / "minimol-source-v1.tar.gz") != report["source_archive_sha256"]
        or sha(stage / "minimol-cyp-data-v1.tar.gz") != report["data_archive_sha256"]
    ):
        raise ValueError("staged archive differs")
    module_count = wheel_matches(paths["wheel"], source)
    quickstart.kit_inputs(paths["kit"])
    cyp_runtime.manifest(paths["cyp"])
    agent_rna.inspect(paths["mrna"])
    agent_rna.inspect(paths["stability"])
    policy = json.loads((source / "configs/rights/model_weights_v11.json").read_text())
    for family in ["mrna", "stability"]:
        manifest = paths[family] / "manifest.json"
        m = json.loads(manifest.read_text())
        bindings = [b for b in policy["bundles"] if b["source_manifest_sha256"] == sha(manifest)]
        if len(bindings) != 1 or bindings[0]["tensors"] != {
            k: v for k, v in m["files"].items() if k.endswith(".pt")
        }:
            raise ValueError("own tensor/license binding mismatch")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    work = out.parent / (out.name + "_build_inputs")
    work.mkdir(exist_ok=False)
    examples = work / "examples"
    examples.mkdir()
    cases = []
    for case in c["examples"]:
        for key in ["input", "reference"]:
            src = ROOT / case[key]
            dest = examples / src.name
            if dest.exists() and sha(dest) != sha(src):
                raise ValueError("conflicting example filenames")
            if not dest.exists():
                shutil.copyfile(src, dest)
        cases.append(
            dict(
                id=case["id"],
                family=case["family"],
                single=case["single"],
                input=Path(case["input"]).name,
                reference=Path(case["reference"]).name,
            )
        )
    for family in ["mrna", "stability"]:
        shutil.copyfile(
            paths[family] / "SOURCE_NOTICE.md", examples / (family + "_SOURCE_NOTICE.md")
        )
    (examples / "README.md").write_text(
        "Annotated validation INPUT examples retain source CC-BY-4.0 attribution in the notices. Reference JSON files are frozen model predictions, not experimental target labels. No new biological evaluation or training is performed by replay.\n"
    )
    m = dict(
        schema="minimol_release_examples_v2",
        cases=cases,
        files={p.name: sha(p) for p in examples.iterdir()},
        experimental_targets_included=False,
    )
    (examples / "manifest.json").write_text(json.dumps(m, indent=2))
    evidence = work / "evidence"
    evidence.mkdir()
    for name, src in c["evidence"].items():
        shutil.copyfile(ROOT / src, evidence / name)
    assets = {}

    def add(src, name, role, license, root=None):
        dest = out / name
        shutil.copyfile(src, dest)
        assets[name] = dict(role=role, license=license, bytes=dest.stat().st_size, sha256=sha(dest))
        if root:
            assets[name]["archive_root"] = root

    def pack(src, name, role, prefix, license):
        archive(src, out / name, prefix)
        p = out / name
        assets[name] = dict(
            role=role, license=license, bytes=p.stat().st_size, sha256=sha(p), archive_root=prefix
        )

    add(
        stage / "minimol-source-v1.tar.gz",
        "minimol-source-v2.tar.gz",
        "source",
        "Apache-2.0 project code; third-party notices retained",
        "source",
    )
    add(
        stage / "minimol-cyp-data-v1.tar.gz",
        "minimol-cyp-data-v1.tar.gz",
        "cyp_data",
        "CC-BY-4.0 source attribution; includes consumed public benchmark targets",
        "cyp-data",
    )
    for family, role, prefix in [
        ("kit", "four_task_models", "kit"),
        ("cyp", "six_cyp_models", "cyp"),
        ("mrna", "full_context_mrl", "mrna"),
        ("stability", "rna_stability", "stability"),
    ]:
        pack(
            paths[family],
            f"minimol-{family}-weights-v2.tar.gz",
            role,
            prefix,
            "Apache-2.0 own tensors; source-specific notices retained",
        )
    pack(
        examples,
        "minimol-examples-v2.tar.gz",
        "annotated_examples",
        "examples",
        "CC-BY-4.0 source sequences/annotations; own reference predictions; retain notices",
    )
    pack(
        evidence,
        "minimol-evidence-v2.tar.gz",
        "evidence",
        "evidence",
        "Minimol aggregate reports; not fresh biological validation",
    )
    add(
        paths["wheel"],
        paths["wheel"].name,
        "runtime_wheel",
        "Apache-2.0 project code; dependency licenses separate",
    )
    add(
        source / "requirements-cpu-lock.txt",
        "requirements-cpu-lock.txt",
        "cpu_dependency_lock",
        "Dependency-specific licenses",
    )
    add(
        Path(__file__).with_name("verify_release_v2.py"),
        "verify_release_v2.py",
        "bootstrap_verifier",
        "Apache-2.0",
    )
    add(
        source / "docs/Unified_Release_Install_v2.md",
        "INSTALL.md",
        "installation_guide",
        "Apache-2.0",
    )
    add(
        source / "docs/Unified_Release_Install_v2.ru.md",
        "INSTALL.ru.md",
        "russian_installation_guide",
        "Apache-2.0",
    )
    release = dict(
        schema="minimol_release_candidate_v2",
        published=False,
        assets=assets,
        profiles=dict(kit=9, cyp=12, mrna=2, stability=4),
        weight_policy="source/configs/rights/model_weights_v11.json",
        source_python_modules_matched=module_count,
        data_scope="six CYP reproduction datasets including consumed public target evidence; annotated RNA VAL inputs and predicted references; no RNA full training tables",
        independent_external_user_acceptance=False,
        independent_lab_confirmation=False,
        automatic_upload=False,
    )
    (out / "release.json").write_text(json.dumps(release, indent=2) + "\n")
    sums = {k: v["sha256"] for k, v in assets.items()} | {"release.json": sha(out / "release.json")}
    (out / "SHA256SUMS").write_text("".join(sums[k] + "  " + k + "\n" for k in sorted(sums)))
    verify(out)
    return dict(
        status="PASS_UNIFIED_LOCAL_RELEASE_ASSETS",
        assets=len(assets),
        total_bytes=sum(v["bytes"] for v in assets.values()),
        profiles=27,
        source_python_modules_matched=module_count,
        manifest_sha256=sha(out / "release.json"),
        uploaded=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(build(a.config, a.out), indent=2))


if __name__ == "__main__":
    main()
