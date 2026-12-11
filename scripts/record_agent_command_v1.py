"""Record one participant CLI execution; never read evaluator keys or create answers."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from minimol.stability_runtime import sha


def record(python, workspace, attempt, name, args):
    python, workspace, attempt = [Path(p).absolute() for p in [python, workspace, attempt]]
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise ValueError("plain execution name required")
    if not args or args[0] not in {
        "minimol.mrna_runtime",
        "minimol.rna_stability_inference",
        "minimol.lab",
    }:
        raise ValueError("native inference/lab module required")
    if json.loads((attempt / "attempt.json").read_text())["kind"] != "local_agent":
        raise ValueError("local-agent receipt runner only")
    logs = attempt / "commands"
    logs.mkdir(exist_ok=True)
    stdoutpath, stderrpath = logs / (name + ".stdout.log"), logs / (name + ".stderr.log")
    start = time.time()
    command = [str(python), "-I", "-m", *args]
    with stdoutpath.open("x") as stdout, stderrpath.open("x") as stderr:
        result = subprocess.run(command, cwd=workspace, stdout=stdout, stderr=stderr, timeout=180)
    receipt = dict(
        command=command,
        cwd=str(workspace),
        started_unix=start,
        elapsed_seconds=time.time() - start,
        exit_code=result.returncode,
        stdout_sha256=sha(stdoutpath),
        stderr_sha256=sha(stderrpath),
        authentication="local operator-recorded execution, not authenticated provider transcript",
    )
    with (logs / (name + ".json")).open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    if result.returncode:
        raise RuntimeError("participant command failed; logs retained")
    print(json.dumps(dict(status="PASS", command=name, seconds=receipt["elapsed_seconds"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    args = a.command[1:] if a.command[:1] == ["--"] else a.command
    record(a.python, a.workspace, a.attempt, a.name, args)
