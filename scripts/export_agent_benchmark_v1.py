"""Export only the verified public task workspace; keep evaluator and runs private."""

import argparse
import gzip
import json
import tarfile
from pathlib import Path

from minimol import agent_benchmark as benchmark
from minimol.stability_runtime import sha


def export(workspace, evaluator, out):
    workspace, evaluator, out = [Path(p).resolve() for p in [workspace, evaluator, out]]
    key, _ = benchmark.verified(workspace, evaluator)
    if any(out.is_relative_to(p) for p in [workspace, evaluator]):
        raise ValueError("archive must be outside workspace and evaluator")
    with (
        out.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, digest in sorted(key["workspace_files"].items()):
            path = benchmark.safe(workspace, name)
            if sha(path) != digest:
                raise ValueError("workspace changed before export")
            info = tar.gettarinfo(str(path), arcname="workspace/" + name)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as payload:
                tar.addfile(info, payload)
    with tarfile.open(out) as tar:
        expected = {"workspace/" + name: digest for name, digest in key["workspace_files"].items()}
        if {m.name for m in tar.getmembers()} != set(expected):
            raise ValueError("archive listing differs")
        import hashlib

        for member in tar.getmembers():
            if (
                not member.isfile()
                or hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                != expected[member.name]
            ):
                raise ValueError("archive payload differs")
    result = dict(
        status="PASS_PUBLIC_WORKSPACE_EXPORT",
        archive_sha256=sha(out),
        bytes=out.stat().st_size,
        files=len(expected),
        evaluator_included=False,
        operator_reference_included=False,
        submissions_included=False,
        independent_agent_evaluated=False,
        source_sha256=sha(__file__),
    )
    benchmark.write(str(out) + ".json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["workspace", "evaluator", "out"]:
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    export(a.workspace, a.evaluator, a.out)
