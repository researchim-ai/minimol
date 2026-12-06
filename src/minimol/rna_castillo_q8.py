"""Per-output-channel INT8 weight storage;decode to FP32 for CPU RNA inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimol import rna_castillo_inference as native

SCHEMA = "minimol_rna_castillo_q8_storage_v1"
FILES = {
    "seed11.pt",
    "seed29.pt",
    "seed47.pt",
    "normalization.json",
    "LICENSE-WEIGHTS",
    "SOURCE_NOTICE.md",
    "MODEL_CARD.md",
}


def pack(state):
    result = {}
    for name, value in state.items():
        value = value.detach().cpu().contiguous()
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError("finite FP32 state required")
        if name.endswith(".weight") and value.ndim >= 2:
            scale = value.abs().flatten(1).amax(1) / 127.0
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            shape = (-1,) + (1,) * (value.ndim - 1)
            q = torch.round(value / scale.reshape(shape)).clamp(-127, 127).to(torch.int8)
            result[name] = dict(q=q, scale=scale)
        else:
            result[name] = value.clone()
    return dict(schema=SCHEMA, state=result)


def unpack(payload):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema", "state"}
        or payload["schema"] != SCHEMA
    ):
        raise ValueError("fixed Q8 storage schema required")
    template = native.Network().state_dict()
    if not isinstance(payload["state"], dict) or set(payload["state"]) != set(template):
        raise ValueError("complete exact RNA state required")
    result = {}
    for name, expected in template.items():
        v = payload["state"][name]
        if name.endswith(".weight") and expected.ndim >= 2:
            if not isinstance(v, dict) or set(v) != {"q", "scale"}:
                raise ValueError("Q8 matrix and per-output-channel scale required")
            q, scale = v["q"], v["scale"]
            if (
                not isinstance(q, torch.Tensor)
                or q.dtype != torch.int8
                or q.shape != expected.shape
                or (q == -128).any()
            ):
                raise ValueError("Q8 shape/dtype mismatch")
            if (
                not isinstance(scale, torch.Tensor)
                or scale.dtype != torch.float32
                or scale.shape != (expected.shape[0],)
                or not torch.isfinite(scale).all()
                or not (scale > 0).all()
            ):
                raise ValueError("positive finite FP32 per-channel scales required")
            v = q.float() * scale.reshape((-1,) + (1,) * (expected.ndim - 1))
        if (
            not isinstance(v, torch.Tensor)
            or v.dtype != torch.float32
            or v.shape != expected.shape
            or not torch.isfinite(v).all()
        ):
            raise ValueError("finite exact FP32 decoded state required")
        result[name] = v
    return result


def manifest(bundle):
    root = Path(bundle).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_rna_castillo_q8_bundle_v1"
        or m["seeds"] != [11, 29, 47]
        or m["context"] != native.CONTEXT
        or m["compute_dtype"] != "float32"
    ):
        raise ValueError("fixed Q8 storage/FP32 compute bundle required")
    if m["runtime_sha256"] != native.sha(__file__) or m["native_runtime_sha256"] != native.sha(
        native.__file__
    ):
        raise ValueError("runtime integrity mismatch")
    if set(m["files"]) != FILES:
        raise ValueError("all fixed weights,normalizer and notices must be hashed")
    for name, digest in m["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or native.sha(p) != digest:
            raise ValueError("Q8 bundle integrity mismatch")
    state = json.loads((root / "normalization.json").read_text())
    if (
        state["fit_split"] != "train"
        or not np.isfinite([state["mean"], state["scale"]]).all()
        or state["scale"] <= 0
    ):
        raise ValueError("finite TRAIN-only normalizer required")
    return root, m, state


def model(bundle, seed):
    if seed not in [11, 29, 47]:
        raise ValueError("fixed seed required")
    root, m, state = manifest(bundle)
    net = native.Network().eval()
    net.load_state_dict(
        unpack(torch.load(root / f"seed{seed}.pt", map_location="cpu", weights_only=True))
    )
    return net, state


def infer(net, sequences, state, batch=1024):
    result = np.empty(len(sequences), float)
    lengths = np.array([len(s) for s in sequences])
    with torch.inference_mode():
        for length in [25, 50]:
            ids = np.flatnonzero(lengths == length)
            for start in range(0, len(ids), batch):
                idx = ids[start : start + batch]
                x = np.zeros((len(idx), 4, length), np.float32)
                for j, i in enumerate(idx):
                    x[j, ["ACGT".index(b) for b in sequences[i]], np.arange(length)] = 1
                pred = net(torch.from_numpy(x)).numpy().astype(float)
                result[idx] = pred * state["scale"] + state["mean"]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite Q8 prediction")
    return result


def predict(bundle, payload, single=False):
    sequences = native.validate(payload)
    _, meta, _ = manifest(bundle)
    if meta["validation_gate_status"] != "PASS":
        raise ValueError("Q8 validation gates must pass before prediction")
    torch.set_num_threads(2)
    values = []
    for seed in [11] if single else [11, 29, 47]:
        net, state = model(bundle, seed)
        values.append(infer(net, sequences, state))
    return [
        dict(mean_ribosome_load=float(p), sequence_length=len(s))
        for p, s in zip(np.mean(values, axis=0), sequences, strict=True)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--single", action="store_true", help="fixed seed11;default three-seed mean")
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        p.error("preserve existing output")
    values = predict(args.bundle, json.loads(Path(args.input).read_text()), args.single)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(
            dict(
                predictions=values,
                models=1 if args.single else 3,
                parameters=37153 if args.single else 111459,
                weight_storage="per_channel_int8",
                compute_dtype="float32",
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
