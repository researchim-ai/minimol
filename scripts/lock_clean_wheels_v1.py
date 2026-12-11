"""Bind every resolved dependency to one downloaded wheel and its SHA256."""

import argparse
import email
import hashlib
import json
import re
import zipfile
from pathlib import Path


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def lock(resolved, wheelhouse, out):
    expected = {}
    for line in Path(resolved).read_text().splitlines():
        name, version = line.split("==")
        key = canonical(name)
        if key in expected or not version or not re.fullmatch(r"[A-Za-z0-9._+-]+", version):
            raise ValueError("unique exact resolved requirements required")
        expected[key] = version
    found = {}
    for path in Path(wheelhouse).iterdir():
        if path.is_symlink() or not path.is_file() or path.suffix != ".whl":
            raise ValueError("wheelhouse must contain only regular wheels")
        with zipfile.ZipFile(path) as archive:
            names = [
                n
                for n in archive.namelist()
                if n.count("/") == 1 and n.endswith(".dist-info/METADATA")
            ]
            if len(names) != 1:
                raise ValueError("one wheel metadata record required")
            metadata = email.message_from_bytes(archive.read(names[0]))
        key, version = canonical(metadata["Name"]), metadata["Version"]
        if key in found or expected.get(key) != version:
            raise ValueError("unexpected version/duplicate wheel")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        found[key] = dict(
            version=version,
            filename=path.name,
            sha256=digest,
            bytes=path.stat().st_size,
        )
    if not expected or set(found) != set(expected):
        raise ValueError("exact complete dependency wheel set required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "requirements-hashed.txt").write_text(
        "\n".join(
            f"{name}=={a['version']} --hash=sha256:{a['sha256']}"
            for name, a in sorted(found.items())
        )
        + "\n"
    )
    (out / "wheels.json").write_text(
        json.dumps(
            dict(
                status="LOCKED_NOT_YET_REPLAYED",
                platform_scope="Linux x86_64/Python3.12",
                wheels=found,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(status="LOCKED", wheels=len(found), bytes=sum(a["bytes"] for a in found.values()))
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("resolved")
    p.add_argument("wheelhouse")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    lock(a.resolved, a.wheelhouse, a.out)


if __name__ == "__main__":
    main()
