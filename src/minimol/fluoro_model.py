"""Shared 85k-parameter fluorescence rank model and explicit mutation-context features."""

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"


def feature(reference, variant):
    if (
        not isinstance(reference, str)
        or not isinstance(variant, str)
        or not 1 <= len(reference) <= 512
        or len(reference) != len(variant)
        or set(reference + variant) - set(AA)
    ):
        raise ValueError("equal-length canonical protein reference/variant,1..512AA required")
    ref = np.fromiter((AA.index(a) for a in reference), dtype=np.int32)
    alt = np.fromiter((AA.index(a) for a in variant), dtype=np.int32)
    changes = np.flatnonzero(ref != alt)
    x = np.zeros(601, dtype=np.float32)
    np.add.at(x, ref[changes] * 20 + alt[changes], 1)
    x[400:420] = np.bincount(ref, minlength=20) / len(ref)
    x[420:440] = np.bincount(alt, minlength=20) / len(ref)
    np.add.at(x, 440 + changes * 16 // len(ref), 1)
    for pos in changes:
        for k, offset in enumerate(range(-3, 4)):
            if 0 <= pos + offset < len(ref):
                x[456 + k * 20 + ref[pos + offset]] += 1
    count = len(changes)
    close = sum(abs(int(a) - int(b)) <= 3 for i, a in enumerate(changes) for b in changes[i + 1 :])
    x[-5:] = [
        count,
        count / len(ref),
        len(ref) / 100,
        (changes[-1] - changes[0]) / len(ref) if count else 0,
        close,
    ]
    return x


def network():
    from torch import nn

    return nn.Sequential(
        nn.Linear(601, 128),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )


def predict(bundle, records):
    import json
    from pathlib import Path

    import torch

    from minimol.agent_rna import sha

    root = Path(bundle)
    m = json.loads((root / "model.json").read_text())
    if m["schema"] != "minimol_fluoro_model_v1" or m["runtime_sha256"] != sha(__file__):
        raise ValueError("frozen fluorescence rank model required")
    for name, digest in m["files"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError("model payload changed")
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 fluorescence records required")
    features = []
    for r in records:
        if set(r) != {"assay_id", "mutated_sequence"} or r["assay_id"] not in m["references"]:
            raise ValueError("explicit supported GFP assay_id/mutated_sequence required")
        features.append(feature(m["references"][r["assay_id"]], r["mutated_sequence"]))
    with np.load(root / "normalization.npz", allow_pickle=False) as d:
        x = (np.stack(features) - d["mean"]) / d["scale"]
    torch.set_num_threads(2)
    net = network().eval()
    net.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        scores = net(torch.from_numpy(x.astype(np.float32))).squeeze(-1).numpy()
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite fluorescence prediction")
    return [
        dict(
            assay_id=r["assay_id"],
            rank_score=float(score),
            units="uncalibrated_relative_brightness_rank",
            cold_protein=r["assay_id"] == m["cold_assay"],
            research_only=True,
        )
        for r, score in zip(records, scores, strict=True)
    ]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    result = predict(args.bundle, json.loads(Path(args.input).read_text()))
    with Path(args.out).open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
