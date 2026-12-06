"""Bounded official BloodMNIST28 acquisition;no downloaded source execution."""

import argparse
import hashlib
import urllib.request

from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file

URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
SIZE = 35461855
MD5 = "7053d0359d879ad8a5505303e11de1dc"


def fetch(out):
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    target = out / "bloodmnist.npz"
    temporary = out / "download.part"
    size = 0
    md5 = hashlib.md5()
    try:
        with urllib.request.urlopen(URL, timeout=45) as source, temporary.open("wb") as sink:
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > SIZE:
                    raise ValueError("reviewed byte budget exceeded")
                sink.write(block)
                md5.update(block)
        if size != SIZE or md5.hexdigest() != MD5:
            raise ValueError("publisher payload changed")
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)
    r = dict(
        schema="minimol_bloodmnist_source_v1",
        url=URL,
        bytes=size,
        publisher_md5=MD5,
        sha256=sha256_file(target),
        rights="LOCAL_USE",
        dataset_license="CC-BY-4.0",
        review="LICENSES/BloodMNIST_Local_Review.md",
        publication=False,
        code_sha256=sha256_file(__file__),
        author_code_or_weights_acquired=False,
        metadata_revision="805b74237fb5bd2db376fd94e50646b6a8905d9d",
    )
    write_json(out / "report.json", r)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(fetch(a.out))
