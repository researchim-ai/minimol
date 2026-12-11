"""Assemble the Research Preview assets from the current source and reviewed bundles."""

import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from check_release_source_v2 import check
from install_own_release_v1 import verify
from stage_release_source_v1 import archive
from verify_release_v2 import members, sha

TOP = {
    ".gitignore",
    "AGENT_TASK.md",
    "DATASETS.md",
    "LICENSE",
    "LICENSE-WEIGHTS",
    "Makefile",
    "README.md",
    "README.ru.md",
    "WEIGHTS_NOTICE.md",
    "pyproject.toml",
    "LICENSES/data_registry.csv",
}
AREAS = {
    "src": {".py"},
    "scripts": {".py"},
    "tests": {".py"},
    "configs": {".json", ".yaml", ".yml"},
    "docs": {".md"},
    "LICENSES": {".md"},
}


def build(out):
    base, manifest = verify("artifacts/own_install_release_v2/release")
    out = Path(out).resolve()
    if not out.is_relative_to(Path("artifacts").resolve()):
        raise ValueError("use a new output directory under artifacts/")
    out.mkdir(parents=True, exist_ok=False)
    source = out / "source"
    source.mkdir()
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        )
        .decode()
        .split("\0")
    )
    for name in sorted(set(paths) - {""}):
        path = Path(name)
        if name not in TOP and path.suffix not in AREAS.get(path.parts[0], set()):
            continue
        if not path.exists():
            continue
        if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError(f"source path is not a regular file: {name}")
        dest = source / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    lock = Path("artifacts/own_clean_install_v1/lock/requirements-hashed.txt")
    proof = json.loads(lock.with_name("offline_verification.json").read_text())
    if proof["status"] != "PASS_REPLAYED_FRESH_OFFLINE" or proof["lock_sha256"] != sha(lock):
        raise ValueError("verified CPU dependency lock required")
    shutil.copyfile(lock, source / "requirements-hashed.txt")
    files = {
        p.relative_to(source).as_posix(): sha(p) for p in sorted(source.rglob("*")) if p.is_file()
    }
    (source / "manifest.json").write_text(json.dumps(dict(files=files), indent=2) + "\n")
    audit = check(source)
    (out / "source-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if audit["status"] != "PASS":
        raise ValueError("source audit failed; inspect source-audit.json")

    release = out / "install"
    shutil.copytree(base, release)
    wheel_folder = out / "dist"
    with tempfile.TemporaryDirectory(prefix="minimol-preview-build-") as tmp:
        build_source = Path(tmp) / "source"
        shutil.copytree(source, build_source)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--no-index",
                str(build_source),
                "-w",
                str(wheel_folder),
            ],
            check=True,
        )
    wheel = wheel_folder / manifest["assets"]["wheel"]["name"]
    with zipfile.ZipFile(wheel) as z:
        expected = {
            p.removeprefix("src/"): digest
            for p, digest in files.items()
            if p.startswith("src/minimol/") and p.endswith(".py")
        }
        from hashlib import sha256

        actual = {
            name: sha256(z.read(name)).hexdigest()
            for name in z.namelist()
            if name.startswith("minimol/") and name.endswith(".py")
        }
        if actual != expected:
            raise ValueError("wheel Python files differ from source snapshot")
    shutil.copyfile(wheel, release / wheel.name)
    manifest["assets"]["wheel"].update(sha256=sha(wheel), bytes=wheel.stat().st_size)
    (release / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify(release)

    downloads = out / "downloads"
    downloads.mkdir()
    archive(source, downloads / "minimol-research-preview-source.tar.gz")
    archive(release, downloads / "minimol-research-preview-install.tar.gz")
    members(downloads / "minimol-research-preview-source.tar.gz", "source")
    members(downloads / "minimol-research-preview-install.tar.gz", "install")
    for role in ["series", "megascale"]:
        item = manifest["assets"][role]
        shutil.copyfile(release / item["name"], downloads / item["name"])
    shutil.copyfile(source / "docs/Research_Preview_Quickstart.md", downloads / "Quickstart.md")
    sums = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(downloads.iterdir()))
    (downloads / "SHA256SUMS").write_text(sums)
    print(json.dumps(dict(source_files=len(files), downloads=str(downloads), source_audit="PASS")))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    build(parser.parse_args().out)
