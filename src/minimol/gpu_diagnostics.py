"""Read-only GPU visibility checks for the current process execution context."""

import argparse
import json
import stat
import subprocess
import sys
from pathlib import Path


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return dict(exit_code=p.returncode, stdout=p.stdout[:16000], stderr=p.stderr[:4000])
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(exit_code=None, error_type=type(e).__name__)


def probe(system_root="/"):
    root = Path(system_root)
    nodes = []
    for path in (root / "dev").glob("nvidia*"):
        if path.name.removeprefix("nvidia").isdigit() and stat.S_ISCHR(path.stat().st_mode):
            nodes.append(str(path))
    driver = root / "proc/driver/nvidia/version"
    try:
        driver_text = driver.read_text()[:1000]
    except OSError:
        driver_text = None
    smi = command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu",
            "--format=csv",
        ]
    )
    torch = command(
        [
            sys.executable,
            "-c",
            "import json,torch;print(json.dumps(dict(version=torch.__version__,cuda_available=torch.cuda.is_available(),device_count=torch.cuda.device_count())))",
        ]
    )
    try:
        cuda = json.loads(torch.get("stdout", ""))
    except (ValueError, TypeError):
        cuda = dict(cuda_available=False, device_count=None, probe_failed=True)
    if smi["exit_code"] == 0 and cuda.get("cuda_available"):
        status = "READY"
    elif not nodes and driver_text:
        status = "DEVICE_NODES_NOT_VISIBLE"
    else:
        status = "GPU_RUNTIME_UNAVAILABLE_IN_THIS_CONTEXT"
    return dict(
        schema="minimol_gpu_visibility_v1",
        status=status,
        device_nodes=sorted(nodes),
        kernel_driver_visible=driver_text is not None,
        kernel_driver=driver_text,
        nvidia_smi=smi,
        torch=cuda,
        torch_process=torch,
        interpretation="Only this process context is checked. Missing device nodes can result from sandbox/container isolation; this is not proof of a broken host GPU/driver.",
        driver_or_system_modified=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists() or out.is_symlink():
        p.error("preserve existing diagnostic receipt")
    result = probe()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
