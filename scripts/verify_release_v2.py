"""Standard-library verification and exclusive unpacking of the unified local release."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

ARCHIVES = {
    "source": "source",
    "cyp_data": "cyp-data",
    "four_task_models": "kit",
    "six_cyp_models": "cyp",
    "full_context_mrl": "mrna",
    "rna_stability": "stability",
    "annotated_examples": "examples",
    "evidence": "evidence",
}
FILES = {
    "runtime_wheel": "runtime",
    "cpu_dependency_lock": "runtime",
    "bootstrap_verifier": ".",
    "installation_guide": ".",
    "russian_installation_guide": ".",
}
NAMES = {
    "cpu_dependency_lock": "requirements-cpu-lock.txt",
    "bootstrap_verifier": "verify_release_v2.py",
    "installation_guide": "INSTALL.md",
    "russian_installation_guide": "INSTALL.ru.md",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def members(path, prefix):
    seen = set()
    regular = set()
    directories = set()
    total = 0
    with tarfile.open(path, "r:gz") as tar:
        for item in tar:
            rel = PurePosixPath(item.name)
            if (
                not rel.parts
                or rel.is_absolute()
                or rel.parts[0] != prefix
                or any(p in {".", ".."} for p in rel.parts)
                or "\\" in item.name
                or str(rel) != item.name.rstrip("/")
                or str(rel) in seen
                or not (item.isfile() or item.isdir())
                or item.size < 0
                or (item.isfile() and len(rel.parts) < 2)
            ):
                raise ValueError("unsafe/duplicate archive member")
            if prefix == "source" and (
                any(p in {".git", ".aws", ".ssh", ".codex", ".agents"} for p in rel.parts)
                or rel.suffix in {".ses", ".sqlite", ".db"}
            ):
                raise ValueError("source history/local state refused")
            if any(str(p) in regular for p in rel.parents) or (
                item.isfile() and str(rel) in directories
            ):
                raise ValueError("archive file/directory collision")
            directories.update(str(p) for p in rel.parents)
            (regular if item.isfile() else directories).add(str(rel))
            seen.add(str(rel))
            total += item.size
            if len(seen) > 10000 or total > 512 * 1024 * 1024 or item.size > 256 * 1024 * 1024:
                raise ValueError("archive exceeds unpacking limits")
    if not regular:
        raise ValueError("archive contains no payload files")
    return total


def verify(directory):
    root = Path(directory).resolve()
    for name in ["release.json", "SHA256SUMS"]:
        if (root / name).is_symlink():
            raise ValueError("release metadata symlinks refused")
    m = json.loads((root / "release.json").read_text())
    if m["schema"] != "minimol_release_candidate_v2" or not m["assets"]:
        raise ValueError("unified v2 release manifest required")
    if {p.name for p in root.iterdir()} != set(m["assets"]) | {"release.json", "SHA256SUMS"}:
        raise ValueError("release must contain exactly listed assets")
    roles = set()
    checks = {"release.json": sha(root / "release.json")}
    total = 0
    for name, a in m["assets"].items():
        if Path(name).name != name or name in {".", "..", "release.json", "SHA256SUMS"}:
            raise ValueError("plain asset filename required")
        p = root / name
        role = a["role"]
        if role not in ARCHIVES | FILES or role in roles:
            raise ValueError("unknown/duplicate release role")
        roles.add(role)
        if (role in NAMES and name != NAMES[role]) or (
            role == "runtime_wheel" and not name.endswith(".whl")
        ):
            raise ValueError("asset filename/role mismatch")
        if (
            p.is_symlink()
            or not p.is_file()
            or p.stat().st_size != a["bytes"]
            or sha(p) != a["sha256"]
        ):
            raise ValueError("release asset checksum/size mismatch")
        checks[name] = a["sha256"]
        if role in ARCHIVES:
            if a.get("archive_root") != ARCHIVES[role]:
                raise ValueError("archive role/root mismatch")
            total += members(p, a["archive_root"])
        elif "archive_root" in a:
            raise ValueError("plain asset must not declare archive root")
        if total > 512 * 1024 * 1024:
            raise ValueError("release exceeds aggregate unpacking limit")
    if roles != set(ARCHIVES) | set(FILES):
        raise ValueError("complete unified release roles required")
    lines = (root / "SHA256SUMS").read_text().splitlines()
    if lines != [checks[k] + "  " + k for k in sorted(checks)]:
        raise ValueError("SHA256SUMS mismatch")
    return root, m


def unpack(directory, out):
    root, m = verify(directory)
    target = Path(out).absolute()
    resolved = target.resolve()
    if resolved.is_relative_to(root) or root.is_relative_to(resolved):
        raise ValueError("unpack output must be separate from release")
    target.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, a in m["assets"].items():
        if a["role"] in ARCHIVES:
            with tarfile.open(root / name, "r:gz") as tar:
                for item in tar:
                    dest = target.joinpath(*PurePosixPath(item.name).parts)
                    if item.isdir():
                        dest.mkdir(parents=True, exist_ok=True)
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(item) as f, dest.open("xb") as output:
                            shutil.copyfileobj(f, output)
                        files[str(dest.relative_to(target))] = sha(dest)
        else:
            dest = target / FILES[a["role"]] / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (root / name).open("rb") as f, dest.open("xb") as output:
                shutil.copyfileobj(f, output)
            files[str(dest.relative_to(target))] = sha(dest)
    receipt = dict(
        schema="minimol_unpacked_release_v2",
        release_manifest_sha256=sha(root / "release.json"),
        profiles=m["profiles"],
        files=files,
        downloads=False,
    )
    with (target / "unpacked.json").open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    return dict(
        status="PASS_UNIFIED_RELEASE_UNPACKED",
        assets=len(m["assets"]),
        files=len(files),
        output=str(target),
        downloads=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    p.add_argument("--unpack", action="store_true")
    p.add_argument("--out")
    a = p.parse_args(argv)
    try:
        if a.unpack != bool(a.out):
            raise ValueError("use --unpack and --out together")
        result = (
            unpack(a.directory, a.out)
            if a.unpack
            else dict(
                status="PASS_UNIFIED_RELEASE_ASSETS",
                assets=len(verify(a.directory)[1]["assets"]),
                downloads=False,
            )
        )
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
