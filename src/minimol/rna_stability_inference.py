"""Inference for the frozen two-species aggregate stability PC1 research bundle."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimol import lab_runtime, mrna_runtime
from minimol import rna_stability_runtime as native


def predict(bundle, payload, single=False):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"context", "records"}
        or not isinstance(single, bool)
    ):
        raise ValueError("explicit species-PC1 context and records required")
    task = int(native.context_ids([payload["context"]])[0])
    records = payload["records"]
    if not isinstance(records, list) or not 1 <= len(records) <= 512:
        raise ValueError("1..512 annotated transcript records required")
    if any(not isinstance(r, dict) or set(r) != {"utr5", "cds", "utr3", "splice"} for r in records):
        raise ValueError("each record requires exact utr5/cds/utr3/splice fields")
    root = Path(bundle)
    m = json.loads((root / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_rna_stability_bundle_v1"
        or m["seeds"] != [11, 29, 47]
        or m["contexts"] != native.CONTEXTS
    ):
        raise ValueError("frozen two-species model bundle required")
    runtime_files = {
        "inference": __file__,
        "network": native.__file__,
        "regions": mrna_runtime.__file__,
        "numeric": lab_runtime.__file__,
    }
    if m["runtime_sha256"] != {k: lab_runtime.sha(p) for k, p in runtime_files.items()}:
        raise ValueError("stability runtime integrity differs")
    expected = {
        "normalization.json",
        "MODEL_CARD.md",
        "SOURCE_NOTICE.md",
        "LICENSE-WEIGHTS",
        "seed11.pt",
        "seed29.pt",
        "seed47.pt",
    }
    if set(m["files"]) != expected:
        raise ValueError("exact inference-only bundle payload required")
    for name, digest in m["files"].items():
        p = root / name
        if p.is_symlink() or lab_runtime.sha(p) != digest:
            raise ValueError("stability bundle integrity differs")
    source = [{k: r[k] for k in mrna_runtime.REGIONS} for r in records]
    maps, mask, numeric = native.encode(source, [r["splice"] for r in records])
    state = json.loads((root / "normalization.json").read_text())
    torch.set_num_threads(2)
    tasks = np.full(len(records), task, np.int64)
    values = []
    for seed in [11] if single else [11, 29, 47]:
        net = native.Network()
        net.load_state_dict(
            torch.load(root / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        values.append(native.predict(net, maps, mask, numeric, tasks, state))
    mean = np.mean(values, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("nonfinite model output")
    return [
        dict(
            prediction=float(v),
            units=payload["context"],
            model_count=len(values),
            research_only=True,
        )
        for v in mean
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--single", action="store_true")
    a = p.parse_args(argv)
    values = predict(a.bundle, json.loads(Path(a.input).read_text()), a.single)
    with Path(a.out).open("x") as f:
        json.dump(values, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
