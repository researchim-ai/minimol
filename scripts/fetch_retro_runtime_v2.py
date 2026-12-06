"""Pinned corpus/stock/TRAIN-only witnesses;never fetch private evaluation answers."""

import argparse
import urllib.request

from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file

REVISION = "59e54ce336297dca637e0d69b6b71eddd1c6c820"
FILES = {
    "library/reactions.jsonl.gz": (
        20082440,
        "28c02ab233027892b4161d98b7f3e00c11fee5b104ebe0c3ce88273f1959b956",
    ),
    "stocks/paroutes-archive-leaves.smi": (
        3469648,
        "fef3c876efa32c2584b171bfd95d3f8d40ec7195d379b2b782d667423d84b1c7",
    ),
    "tasks-private/train.jsonl": (
        29083532,
        "cf764fec0c15afee12722a811e27b68d60a1028dd4d250f703df6d314c98cdf7",
    ),
}


def fetch(out):
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    files = {}
    for name, (expected, pin) in FILES.items():
        url = f"https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/{REVISION}/{name}?download=true"
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        temporary = target.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=45) as source, temporary.open("wb") as sink:
                while block := source.read(1024 * 1024):
                    size += len(block)
                    if size > expected:
                        raise ValueError("reviewed source byte budget exceeded")
                    sink.write(block)
            if size != expected or sha256_file(temporary) != pin:
                raise ValueError("source changed")
            temporary.rename(target)
        finally:
            temporary.unlink(missing_ok=True)
        files[name] = dict(bytes=size, sha256=pin, url=url)
    r = dict(
        schema="minimol_retro_runtime_source_v2",
        revision=REVISION,
        files=files,
        rights="LOCAL_USE",
        review="LICENSES/Retro_Corpus_Verifier_Review.md",
        private_train_acquired=True,
        private_evaluation_acquired=False,
        author_code_executed=False,
        publication=False,
        code_sha256=sha256_file(__file__),
    )
    write_json(out / "report.json", r)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(fetch(a.out))
