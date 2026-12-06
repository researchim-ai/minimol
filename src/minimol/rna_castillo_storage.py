"""FP16 or mixed Q8-convolution/FP16-readout storage;FP32 native CPU computation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimol import rna_castillo_inference as native
from minimol import rna_castillo_q8 as q8

RECIPES = ["fp16", "q8conv_fp16head"]


def pack(state, recipe):
    if recipe not in RECIPES:
        raise ValueError("fixed storage recipe required")
    prepared = q8.pack(state)
    result = {}
    for name, value in state.items():
        value = value.detach().cpu()
        if name.endswith(".weight") and value.ndim >= 2:
            value = (
                prepared["state"][name]
                if recipe == "q8conv_fp16head" and value.ndim == 3
                else value.half()
            )
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
            raise ValueError("finite storage tensors required")
        result[name] = value
    return dict(schema="minimol_rna_castillo_storage_state_v1", recipe=recipe, state=result)


def unpack(payload):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema", "recipe", "state"}
        or payload["schema"] != "minimol_rna_castillo_storage_state_v1"
        or payload["recipe"] not in RECIPES
    ):
        raise ValueError("fixed precision storage state required")
    template = native.Network().state_dict()
    if not isinstance(payload["state"], dict) or set(payload["state"]) != set(template):
        raise ValueError("complete exact state required")
    output = {}
    for name, expected in template.items():
        v = payload["state"][name]
        matrix = name.endswith(".weight") and expected.ndim >= 2
        if matrix and payload["recipe"] == "q8conv_fp16head" and expected.ndim == 3:
            if not isinstance(v, dict) or set(v) != {"q", "scale"}:
                raise ValueError("fixed Q8 convolution required")
            q, scale = v["q"], v["scale"]
            if (
                not isinstance(q, torch.Tensor)
                or q.dtype != torch.int8
                or q.shape != expected.shape
                or q.eq(-128).any()
            ):
                raise ValueError("Q8 convolution shape/dtype/range mismatch")
            if (
                not isinstance(scale, torch.Tensor)
                or scale.dtype != torch.float32
                or scale.shape != (expected.shape[0],)
                or not torch.isfinite(scale).all()
                or not (scale > 0).all()
            ):
                raise ValueError("positive finite per-channel scales required")
            v = q.float() * scale.reshape((-1,) + (1,) * (expected.ndim - 1))
        else:
            dtype = torch.float16 if matrix else torch.float32
            if not isinstance(v, torch.Tensor) or v.dtype != dtype or v.shape != expected.shape:
                raise ValueError("precision shape/dtype mismatch")
            v = v.float()
        if not torch.isfinite(v).all():
            raise ValueError("nonfinite decoded parameter")
        output[name] = v
    return output


def manifest(bundle):
    root = Path(bundle).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_rna_castillo_storage_bundle_v1"
        or m["recipe"] not in RECIPES
        or m["seeds"] != [11, 29, 47]
        or m["context"] != native.CONTEXT
        or m["compute_dtype"] != "float32"
    ):
        raise ValueError("fixed native precision-storage bundle required")
    expected = {
        "storage": native.sha(__file__),
        "q8": native.sha(q8.__file__),
        "native": native.sha(native.__file__),
    }
    if m["runtime_sha256"] != expected or set(m["files"]) != q8.FILES:
        raise ValueError("complete runtime/weight integrity required")
    for name, digest in m["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or native.sha(p) != digest:
            raise ValueError("storage bundle integrity mismatch")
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
    payload = torch.load(root / f"seed{seed}.pt", map_location="cpu", weights_only=True)
    if payload["recipe"] != m["recipe"]:
        raise ValueError("manifest/state recipe mismatch")
    net = native.Network().eval()
    net.load_state_dict(unpack(payload))
    return net, state


def predict(bundle, payload, single=False):
    sequences = native.validate(payload)
    _, meta, _ = manifest(bundle)
    if meta["validation_gate_status"] != "PASS":
        raise ValueError("storage validation gates must pass before prediction")
    torch.set_num_threads(2)
    values = []
    for seed in [11] if single else [11, 29, 47]:
        net, state = model(bundle, seed)
        values.append(q8.infer(net, sequences, state))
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
                compute_dtype="float32",
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
