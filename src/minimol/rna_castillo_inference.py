"""Portable fresh-only37k RNA inference;no training/source-data dependencies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CONTEXT = dict(
    cell="HEK293T",
    reporter="eGFP",
    chemistry="unmodified_U",
    leader="CastilloHair2024_fully_random_end",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(4, 32, eps=1e-5)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, 32, 7, padding=3), Norm(), nn.SiLU())
        self.branches = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(32, 32, 5, padding=2 * d, dilation=d), Norm(), nn.SiLU())
                for d in [2, 4]
            ]
        )
        self.gates = nn.Parameter(torch.zeros(2, 32))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1600, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 4 or x.shape[2] not in {25, 50}:
            raise ValueError("exact homogeneous25/50nt bucket required")
        length = x.shape[2]
        x = F.silu(self.stem[1].norm(self.stem[0](x)))
        for gate, branch in zip(self.gates, self.branches, strict=True):
            x = x + torch.sigmoid(gate)[None, :, None] * F.silu(branch[1].norm(branch[0](x)))
        return self.head(F.pad(x, (50 - length, 0))).squeeze(1)


def validate(payload):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"context", "sequences"}
        or payload["context"] != CONTEXT
    ):
        raise ValueError("exact HEK293T/eGFP/unmodified_U/random-end context required")
    sequences = payload["sequences"]
    if (
        not isinstance(sequences, list)
        or not 1 <= len(sequences) <= 4096
        or any(
            not isinstance(s, str) or len(s) not in {25, 50} or set(s) - set("ACGT")
            for s in sequences
        )
    ):
        raise ValueError("1..4096 exact directional25/50nt ACGT strings required")
    return sequences


def predict(bundle, payload, single=False):
    sequences = validate(payload)
    root = Path(bundle).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_rna_castillo_portable_v1"
        or m["seeds"] != [11, 29, 47]
        or m["runtime_sha256"] != sha(__file__)
        or m["context"] != CONTEXT
    ):
        raise ValueError("verified fresh-only native bundle required")
    if set(m["files"]) != {
        "seed11.pt",
        "seed29.pt",
        "seed47.pt",
        "normalization.json",
        "LICENSE-WEIGHTS",
        "SOURCE_NOTICE.md",
        "MODEL_CARD.md",
    }:
        raise ValueError("all fixed weights,normalizer and notices must be hashed")
    for name, digest in m["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or sha(p) != digest:
            raise ValueError("native bundle integrity mismatch")
    state = json.loads((root / "normalization.json").read_text())
    if (
        state["fit_split"] != "train"
        or not np.isfinite([state["mean"], state["scale"]]).all()
        or state["scale"] <= 0
    ):
        raise ValueError("finite TRAIN-only normalizer required")
    values = []
    torch.set_num_threads(2)
    lengths = np.array([len(s) for s in sequences])
    for seed in [11] if single else [11, 29, 47]:
        net = Network().eval()
        net.load_state_dict(
            torch.load(root / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        result = np.empty(len(sequences), float)
        with torch.inference_mode():
            for length in [25, 50]:
                ids = np.flatnonzero(lengths == length)
                for start in range(0, len(ids), 1024):
                    idx = ids[start : start + 1024]
                    x = np.zeros((len(idx), 4, length), np.float32)
                    for j, i in enumerate(idx):
                        x[j, ["ACGT".index(b) for b in sequences[i]], np.arange(length)] = 1
                    pred = net(torch.from_numpy(x)).numpy().astype(float)
                    result[idx] = pred * state["scale"] + state["mean"]
        values.append(result)
    pred = np.mean(values, axis=0)
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite native RNA prediction")
    return [
        dict(mean_ribosome_load=float(p), sequence_length=len(s))
        for p, s in zip(pred, sequences, strict=True)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["predict"])
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--single", action="store_true", help="fixed seed11;default fixed11/29/47 arithmetic mean"
    )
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
                models=1 if args.single else 3,
                parameters=37153 if args.single else 111459,
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
