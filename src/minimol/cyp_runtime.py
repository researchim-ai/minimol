"""Portable six-endpoint CYP single/fixed-ensemble inference;no research-module imports."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from minimol import cyp_inference as native


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(bundle):
    root = Path(bundle).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_cyp_binary_bundle_v1"
        or m["endpoints"] != native.ENDPOINTS
        or m["seeds"] != native.SEEDS
    ):
        raise ValueError("reviewed six CYP endpoints and fixed three seeds required")
    if m["code_pins"] != dict(native=sha(native.__file__), runtime=sha(__file__)):
        raise ValueError("frozen CYP runtime changed")
    expected = {"LICENSE-WEIGHTS", "SOURCE_NOTICE.md", "MODEL_CARD.md"}
    for endpoint in native.ENDPOINTS:
        expected.add(endpoint + "/normalization.json")
        expected.update(endpoint + f"/seed{seed}.pt" for seed in native.SEEDS)
    if set(m["files"]) != expected:
        raise ValueError("exact inference-only payload required")
    for name, digest in m["files"].items():
        path = root / name
        resolved = path.resolve()
        if not resolved.is_relative_to(root) or path.is_symlink() or sha(path) != digest:
            raise ValueError("CYP bundle integrity mismatch")
    return root, m


def predict(bundle, payload, single=False):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"endpoint", "smiles"}
        or payload["endpoint"] not in native.ENDPOINTS
    ):
        raise ValueError("exact endpoint and smiles fields required")
    rows = payload["smiles"]
    endpoint = payload["endpoint"]
    if (
        not isinstance(single, bool)
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= 4096
        or any(not isinstance(s, str) or len(s) > 8192 for s in rows)
    ):
        raise ValueError("1..4096 SMILES strings<=8192characters and boolean single required")
    root, m = manifest(bundle)
    state = json.loads((root / endpoint / "normalization.json").read_text())
    if (
        state["fit_split"] != "train"
        or len(state["descriptor_mean"]) != 8
        or len(state["descriptor_scale"]) != 8
        or not np.isfinite(
            state["descriptor_mean"] + state["descriptor_scale"] + [state["train_positive_prior"]]
        ).all()
        or min(state["descriptor_scale"]) <= 0
        or not 0 <= state["train_positive_prior"] <= 1
    ):
        raise ValueError("finite TRAIN-only CYP normalizer/prior required")
    torch.set_num_threads(2)
    x, valid = native.features(rows)
    nx = native.normalize(x, state)
    values = []
    for seed in [11] if single else native.SEEDS:
        net = native.Network()
        net.load_state_dict(
            torch.load(root / endpoint / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        if sum(p.numel() for p in net.parameters()) != 207217:
            raise ValueError("fixed CYP architecture required")
        values.append(native.probabilities(net, nx, state, valid))
    mean = np.mean(values, axis=0)
    label = "substrate" if "substrate" in endpoint else "inhibitor"
    return [
        dict(
            endpoint=endpoint,
            probability=float(v),
            positive_label=label,
            valid_structure=bool(ok),
            fallback=None if ok else "fixed_train_positive_prior",
        )
        for v, ok in zip(mean, valid, strict=True)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--single", action="store_true")
    args = p.parse_args(argv)
    dest = Path(args.out)
    if dest.exists():
        p.error("preserve existing output")
    result = predict(args.bundle, json.loads(Path(args.input).read_text()), args.single)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as stream:
        json.dump(
            dict(
                predictions=result,
                active_parameters=207217 if args.single else 621651,
                models=1 if args.single else 3,
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
