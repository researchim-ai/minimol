#!/usr/bin/env python3
"""One authorized sequential context ablation, not an experiment sweep."""

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

ROOT = Path("artifacts/reg_context_control_queue_v1")
PARENT = Path("artifacts/reg_window_lr_control_v1/execution/status.json")


def main():
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / "status.json").exists():
            raise ValueError("preserve queue; inspect existing state, no automatic retry")
        files = [
            __file__, "scripts/run_reg_context_control_v1.py",
            "configs/evaluation/reg_context_control_v1.json",
            "docs/Reg_Context_Control_Protocol.md", "tests/unit/test_reg_context_control.py",
            "src/minimol/training/reg_independent_window.py",
        ]
        hashes = {f: sha256_file(f) for f in files}
        started = time.time()

        def save(status, **extra):
            atomic_json(ROOT / "status.json", dict(
                status=status, pid=os.getpid(), started_unix=started,
                waiting_for=str(PARENT), source_hashes=hashes, **extra,
            ))

        save("WAITING_FOR_LR_CONTROL")
        while True:
            if time.time()-started > 12600:
                save("BLOCKED_WAIT_LIMIT_NO_TRAINING")
                return
            state = json.loads(PARENT.read_text())
            if state["status"] == "completed":
                break
            if state["status"] != "running":
                save("BLOCKED_PARENT_NOT_COMPLETED", parent_status=state["status"])
                return
            time.sleep(15)
        if any(sha256_file(f) != h for f, h in hashes.items()):
            save("BLOCKED_QUEUED_SOURCE_CHANGED")
            return
        # The stage runner verifies completed receipts and budget before any GPU work.
        save("STARTING_CONTEXT_CONTROL")
        with (ROOT / "context.log").open("ab", buffering=0) as log:
            result = subprocess.run(
                [".venv/bin/python", "scripts/run_reg_context_control_v1.py"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                check=False,
            )
        save("FINISHED" if result.returncode == 0 else "FAILED", return_code=result.returncode)


if __name__ == "__main__":
    main()
