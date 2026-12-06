"""Fetch only the pinned train-visible template dictionary;never all templates."""

import argparse
import urllib.request

from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file

REVISION = "59e54ce336297dca637e0d69b6b71eddd1c6c820"
SIZE = 3642156
SHA = "3c64d9caa44bed8fe02575da65d7dbf35c2046954528969f29a7def40d6f6c81"


def fetch(out):
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    url = f"https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/{REVISION}/library/templates-visible.json?download=true"
    with urllib.request.urlopen(url, timeout=45) as source:
        body = source.read(SIZE + 1)
    if len(body) != SIZE:
        raise ValueError("visible-template byte budget changed")
    target = out / "templates-visible.json"
    target.write_bytes(body)
    if sha256_file(target) != SHA:
        raise ValueError("visible-template payload changed")
    r = dict(
        schema="minimol_retro_visible_templates_v1",
        revision=REVISION,
        bytes=SIZE,
        sha256=SHA,
        url=url,
        rights="LOCAL_USE",
        all_templates_acquired=False,
        private_evaluation_acquired=False,
        code_sha256=sha256_file(__file__),
    )
    write_json(out / "report.json", r)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(fetch(a.out))
