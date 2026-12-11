"""Whole-region binned-trimer CNN inference, distinct from the fixed eGFP UTR model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol import lab_runtime

CONTEXT = dict(study="Sugimoto2022", cell="human_kidney_cancer", endpoint="reported_isoform_MRL")
REGIONS = ["utr5", "cds", "utr3"]
BINS = 16


def encode(records):
    if not isinstance(records, list) or not 1 <= len(records) <= 50000:
        raise ValueError("1..50000 explicit region records required")
    maps = np.zeros((len(records), 3, 64, BINS), np.float32)
    mask = np.zeros((len(records), 3, BINS), bool)
    numeric = np.zeros((len(records), 18), np.float32)
    table = np.full(256, 255, np.uint8)
    table[np.frombuffer(b"ACGT", np.uint8)] = np.arange(4, dtype=np.uint8)
    for i, record in enumerate(records):
        if set(record) != set(REGIONS):
            raise ValueError("exact utr5/cds/utr3 fields required")
        for j, key in enumerate(REGIONS):
            value = record[key]
            if not isinstance(value, str) or len(value) > 25000 or set(value) - set("ACGT"):
                raise ValueError(
                    "regions require unmodified uppercase ACGT, <=25000nt; empty UTRs allowed"
                )
            if key == "cds" and (not value or len(value) % 3):
                raise ValueError("complete annotated coding span required")
            n = len(value)
            letters = table[np.frombuffer(value.encode(), np.uint8)].astype(np.int32)
            composition = np.bincount(letters, minlength=4) / max(n, 1)
            numeric[i, j * 6 : (j + 1) * 6] = [
                np.log1p(n),
                *composition,
                np.log1p(value.count("ATG")),
            ]
            if n < 3:
                continue
            codes = letters[:-2] * 16 + letters[1:-1] * 4 + letters[2:]
            bins = np.arange(n - 2) * BINS // (n - 2)
            counts = np.bincount(codes * BINS + bins, minlength=64 * BINS).reshape(64, BINS)
            totals = np.bincount(bins, minlength=BINS)
            maps[i, j] = counts / np.maximum(totals, 1)[None, :]
            mask[i, j] = totals > 0
    return maps, mask, numeric


def flat(maps, mask, numeric):
    return np.concatenate(
        [maps.reshape(len(maps), -1), mask.reshape(len(mask), -1).astype(np.float32), numeric],
        axis=1,
    )


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(64, 24, 3, padding=1)
        self.depth = nn.Conv1d(24, 24, 3, padding=2, dilation=2, groups=24)
        self.point = nn.Conv1d(24, 24, 1)
        self.gate = nn.Parameter(torch.zeros(24))
        self.position = nn.Parameter(torch.zeros(3, BINS))
        self.head = nn.Sequential(
            nn.Linear(234, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )

    def forward(self, maps, mask, numeric):
        n = len(maps)
        m = mask.reshape(n * 3, 1, BINS)
        h = torch.nn.functional.silu(self.stem(maps.reshape(n * 3, 64, BINS))) * m
        h = (
            h
            + torch.sigmoid(self.gate)[None, :, None]
            * torch.nn.functional.silu(self.point(self.depth(h)))
        ) * m
        h = h.reshape(n, 3, 24, BINS)
        mean = h.sum(-1) / mask.sum(-1).clamp(min=1)[:, :, None]
        maximum = h.masked_fill(~mask[:, :, None, :], -1e9).amax(-1)
        maximum = torch.where(mask.any(-1)[:, :, None], maximum, 0.0)
        weights = torch.softmax(
            self.position[None].expand(n, -1, -1).masked_fill(~mask, -1e9), dim=-1
        )
        weighted = (h * weights[:, :, None, :]).sum(-1)
        regions = torch.cat([mean, maximum, weighted], dim=-1).reshape(n, -1)
        return self.head(torch.cat([regions, numeric], dim=-1)).squeeze(1)


def neural_predict(net, maps, mask, numeric, state, batch=512):
    net.eval()
    values = []
    normalized = (numeric - state["numeric_mean"]) / state["numeric_scale"]
    with torch.inference_mode():
        for i in range(0, len(maps), batch):
            pred = net(
                torch.from_numpy(maps[i : i + batch]),
                torch.from_numpy(mask[i : i + batch]),
                torch.from_numpy(normalized[i : i + batch].astype(np.float32)),
            )
            values.extend(
                pred.cpu().numpy().astype(float) * state["target_scale"] + state["target_mean"]
            )
    return np.asarray(values, float)


def predict(bundle, payload, single=False):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"context", "records"}
        or payload["context"] != CONTEXT
        or not isinstance(single, bool)
    ):
        raise ValueError("explicit Sugimoto source context and region records required")
    root = Path(bundle).resolve()
    m = json.loads((root / "manifest.json").read_text())
    if (
        m["schema"] != "minimol_mrna_region_bundle_v1"
        or m["runtime_sha256"] != lab_runtime.sha(__file__)
        or m["seeds"] != [11, 29, 47]
    ):
        raise ValueError("frozen full-context model bundle required")
    expected = {"normalization.json", "MODEL_CARD.md", "LICENSE-WEIGHTS", "SOURCE_NOTICE.md"} | {
        f"seed{s}.pt" for s in [11, 29, 47]
    }
    if set(m["files"]) != expected:
        raise ValueError("inference-only exact payload required")
    for name, digest in m["files"].items():
        p = root / name
        if p.is_symlink() or lab_runtime.sha(p) != digest:
            raise ValueError("full-context bundle integrity mismatch")
    state = json.loads((root / "normalization.json").read_text())
    maps, mask, numeric = encode(payload["records"])
    torch.set_num_threads(2)
    values = []
    for seed in [11] if single else [11, 29, 47]:
        net = Network()
        net.load_state_dict(
            torch.load(root / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        values.append(neural_predict(net, maps, mask, numeric, state))
    mean = np.mean(values, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("nonfinite model output")
    return [
        dict(prediction=float(v), units="source_reported_MRL", model_count=len(values))
        for v in mean
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--single", action="store_true")
    a = p.parse_args(argv)
    result = predict(a.bundle, json.loads(Path(a.input).read_text()), a.single)
    with Path(a.out).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
