"""Immutable float32 prefix features; source/split/order identity bound to hashes."""

import json
from pathlib import Path

import numpy as np

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def load_features(root, expected):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("schema") != "reg_prefix_feature_store_v1"
        or manifest.get("identity") != expected
    ):
        raise ValueError("feature source/split/order identity mismatch")
    paths = {
        f"{split}/{field}.npy"
        for split in ["train", "validation"]
        for field in ["features", "base_mu"]
    }
    if set(manifest["files"]) != paths:
        raise ValueError("complete train/validation feature hash coverage required")
    for name, digest in manifest["files"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("feature cache checksum mismatch")
    arrays = {}
    for split in ["train", "validation"]:
        arrays[split] = {
            key: np.load(root / split / (key + ".npy"), mmap_mode="r", allow_pickle=False)
            for key in ["features", "base_mu"]
        }
        n = expected["rows"][split]
        for key, width in [("features", 576), ("base_mu", 3)]:
            value = arrays[split][key]
            if (
                value.shape != (n, width)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError("finite float32 row-aligned feature arrays required")
    return arrays, manifest


def seal_features(root, identity):
    root = Path(root)
    manifest = {
        "schema": "reg_prefix_feature_store_v1",
        "identity": identity,
        "files": {
            f"{split}/{field}.npy": sha256_file(root / split / (field + ".npy"))
            for split in ["train", "validation"]
            for field in ["features", "base_mu"]
        },
        "labels_stored": False,
        "license_status": "LOCAL_USE",
        "test_labels_opened": False,
    }
    atomic_json(root / "manifest.json", manifest)
    return manifest
