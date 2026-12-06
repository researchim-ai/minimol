"""Portable CPU RNA/MRL inference. Requires Python and torch; no Minimol installation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ASSAY = "GSM4084997|HEK293T|eGFP|chemistry_inferred_unmodified_U"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


class MaskedGroupNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(4, 32, eps=1e-5)

    def forward(self, x, mask):
        batch, channels, length = x.shape
        valid = mask[:, None, :, :]
        z = x.masked_fill(~mask, 0).reshape(batch, 4, 8, length)
        count = valid.sum((2, 3), keepdim=True) * 8
        mean = z.sum((2, 3), keepdim=True) / count
        variance = ((z - mean).square().masked_fill(~valid, 0)).sum((2, 3), keepdim=True) / count
        y = ((z - mean) * torch.rsqrt(variance + self.norm.eps)).reshape(batch, channels, length)
        y = y * self.norm.weight[None, :, None] + self.norm.bias[None, :, None]
        return y.masked_fill(~mask, 0)


class Gated63k(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, 32, 7, padding=3), MaskedGroupNorm(), nn.SiLU())
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(32, 32, 5, padding=2 * d, dilation=d), MaskedGroupNorm(), nn.SiLU()
                )
                for d in [2, 4]
            ]
        )
        self.gates = nn.Parameter(torch.zeros(2, 32))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3200, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(self, x, mask):
        x = x.masked_fill(~mask, 0)
        x = F.silu(self.stem[1](self.stem[0](x), mask))
        for gate, branch in zip(self.gates, self.branches, strict=True):
            b = F.silu(branch[1](branch[0](x), mask))
            x = (x + torch.sigmoid(gate)[None, :, None] * b).masked_fill(~mask, 0)
        return self.head(x).squeeze(1)


def encode(sequences):
    x = torch.zeros(len(sequences), 4, 100)
    mask = torch.zeros(len(sequences), 1, 100, dtype=torch.bool)
    for i, sequence in enumerate(sequences):
        if (
            not isinstance(sequence, str)
            or not 25 <= len(sequence) <= 100
            or set(sequence) - set("ACGT")
        ):
            raise ValueError(
                "uppercase ACGT sequence of length25..100 required; no truncation or chemistry inference"
            )
        start = 100 - len(sequence)
        mask[i, :, start:] = True
        for j, base in enumerate(sequence, start):
            x[i, "ACGT".index(base), j] = 1
    return x, mask


def load(bundle):
    root = Path(bundle).resolve()
    manifest = read_json(root / "manifest.json")
    if (
        manifest.get("schema") != "minimol_rna_inference_bundle_v1"
        or manifest.get("assay_id") != ASSAY
        or manifest.get("rights") != "LOCAL_USE"
        or manifest.get("family") != "gated63k"
    ):
        raise ValueError("unsupported RNA bundle/assay/rights/family")
    count = len(manifest["members"])
    if count not in {1, 3} or manifest["weights"] != [1 / count] * count:
        raise ValueError("one model or fixed equal-weight three-member ensemble required")
    if manifest["parameters"] != 62753 * count:
        raise ValueError("parameter budget mismatch")
    if [m["seed"] for m in manifest["members"]] != ([11] if count == 1 else [11, 29, 47]):
        raise ValueError("fixed seed order required")
    expected = {"inference.py", "normalization.json"} | {f"member_{i}.pt" for i in range(count)}
    if set(manifest["files"]) != expected:
        raise ValueError("inference-only file allowlist mismatch")
    actual = {p.name for p in root.iterdir()}
    if actual != expected | {"manifest.json"}:
        raise ValueError("bundle contains unexpected files or directories")
    for name in expected:
        path = root / name
        if path.is_symlink() or not path.is_file() or sha256(path) != manifest["files"][name]:
            raise ValueError("bundle file missing or changed")
    if sha256(root / "inference.py") != sha256(__file__):
        raise ValueError("inference runtime changed")
    stats = read_json(root / "normalization.json")
    if (
        set(stats) != {"mean", "scale", "fit_split"}
        or stats["fit_split"] != "train"
        or any(
            isinstance(stats[k], bool)
            or not isinstance(stats[k], (int, float))
            or not math.isfinite(stats[k])
            for k in ["mean", "scale"]
        )
        or stats["scale"] <= 0
    ):
        raise ValueError("finite positive TRAIN normalization required")
    loaded = []
    for i in range(count):
        model = Gated63k()
        model.load_state_dict(
            torch.load(root / f"member_{i}.pt", map_location="cpu", weights_only=True)
        )
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite model weights")
        model.eval()
        loaded.append(model)
    return loaded, stats, manifest


def predict_loaded(loaded, stats, records, *, batch_size=512):
    if not isinstance(records, list) or not records or not 1 <= batch_size <= 1024:
        raise ValueError("nonempty records and bounded batch required")
    if any(not isinstance(r, dict) or r.get("assay_id") != ASSAY for r in records):
        raise ValueError("explicit matched assay_id required")
    result = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            x, mask = encode([r.get("sequence") for r in records[start : start + batch_size]])
            # Float64 unscaling and mean match the frozen NumPy training runtime.
            values = torch.stack(
                [model(x, mask).double() * stats["scale"] + stats["mean"] for model in loaded]
            ).mean(0)
            if not torch.isfinite(values).all():
                raise ValueError("nonfinite prediction")
            result.extend(dict(prediction=float(v), units="ribosomes_per_mRNA") for v in values)
    return result


def predict(bundle, records, *, batch_size=512):
    models, stats, _ = load(bundle)
    return predict_loaded(models, stats, records, batch_size=batch_size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    try:
        result = predict(args.bundle, read_json(args.input))
        with Path(args.out).open("x") as output:
            json.dump(result, output, allow_nan=False)
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(2, f"rna-inference: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
