"""Standard-library-only verification and safe unpacking of a local Minimol release."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_members(path, prefix):
    seen = set()
    size = 0
    with tarfile.open(path, "r:gz") as tar:
        for info in tar:
            rel = PurePosixPath(info.name)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not rel.parts
                or rel.parts[0] != prefix
                or "\\" in info.name
                or info.name in seen
                or not (info.isfile() or info.isdir())
            ):
                raise ValueError("unsafe/duplicate archive member")
            seen.add(info.name)
            size += info.size
            if len(seen) > 10000 or size > 512 * 1024 * 1024:
                raise ValueError("archive exceeds unpacking limits")
            if prefix == "source" and (
                any(p in {".git", ".aws", ".ssh", ".codex", ".agents"} for p in rel.parts)
                or rel.suffix in {".ses", ".sqlite", ".db"}
            ):
                raise ValueError("source archive contains local state/history")
    return size


def verify(directory):
    root = Path(directory).resolve()
    if any((root / name).is_symlink() for name in ["release.json", "SHA256SUMS"]):
        raise ValueError("release metadata symlinks refused")
    m = json.loads((root / "release.json").read_text())
    if m["schema"] != "minimol_release_candidate_v1" or not m["assets"]:
        raise ValueError("supported release manifest required")
    expected = set(m["assets"]) | {"release.json", "SHA256SUMS"}
    if {p.name for p in root.iterdir()} != expected:
        raise ValueError("release must contain exactly the listed assets")
    checks = {"release.json": sha(root / "release.json")}
    prefixes = set()
    for name, a in m["assets"].items():
        if Path(name).name != name or name in {".", "..", "release.json", "SHA256SUMS"}:
            raise ValueError("release asset must be a plain filename")
        p = root / name
        if (
            p.is_symlink()
            or not p.is_file()
            or p.stat().st_size != a["bytes"]
            or sha(p) != a["sha256"]
        ):
            raise ValueError("release asset checksum/size mismatch")
        checks[name] = a["sha256"]
        if a.get("archive_root"):
            if (
                a["archive_root"] not in {"source", "kit", "bundle", "cyp-data"}
                or a["archive_root"] in prefixes
            ):
                raise ValueError("fixed unique archive roots required")
            prefixes.add(a["archive_root"])
            archive_members(p, a["archive_root"])
    lines = (root / "SHA256SUMS").read_text().splitlines()
    if lines != [checks[name] + "  " + name for name in sorted(checks)]:
        raise ValueError("SHA256SUMS differs from checked assets/manifest")
    return root, m


def unpack(directory, out):
    root, m = verify(directory)
    target = Path(out).resolve()
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("unpack output must be separate from release directory")
    target.mkdir(parents=True, exist_ok=False)
    for name, a in m["assets"].items():
        if a.get("archive_root"):
            with tarfile.open(root / name, "r:gz") as tar:
                for info in tar:
                    dest = target.joinpath(*PurePosixPath(info.name).parts)
                    if info.isdir():
                        dest.mkdir(parents=True, exist_ok=True)
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(info) as source, dest.open("xb") as stream:
                        shutil.copyfileobj(source, stream)
        elif a["role"] in {"runtime_wheel", "cpu_dependency_lock"}:
            (target / "runtime").mkdir(exist_ok=True)
            shutil.copyfile(root / name, target / "runtime" / name)
    return dict(
        status="PASS_VERIFIED_AND_UNPACKED",
        assets=len(m["assets"]),
        output=str(target),
        downloads=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    p.add_argument("--unpack", action="store_true")
    p.add_argument("--out")
    args = p.parse_args(argv)
    try:
        if args.unpack != bool(args.out):
            raise ValueError("use --unpack and --out together")
        result = (
            unpack(args.directory, args.out)
            if args.unpack
            else dict(
                status="PASS_RELEASE_ASSETS",
                assets=len(verify(args.directory)[1]["assets"]),
                downloads=False,
            )
        )
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
