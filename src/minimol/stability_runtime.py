"""Portable evaluated protein-stability inference, NumPy/Torch only.

Weights and quality are supplied separately; no repository, source data, training
backend or network access is required. Runtime module bytes remain hash pinned.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

RUNTIME_MODULES = (
    "minimol.stability_runtime",
    "minimol.stability_candidates",
    "minimol.fluoro_model",
    "minimol.fluoro_projection",
)
PAYLOAD = {
    "model.json",
    "quality.json",
    "verification.json",
    "SOURCE_NOTICE.md",
    "LICENSE-WEIGHTS",
    "ridge.npz",
    "additive_seed11.pt",
    "additive_seed29.pt",
    "additive_seed47.pt",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def runtime_hashes():
    return {name: sha(importlib.import_module(name).__file__) for name in RUNTIME_MODULES}


def load(package):
    root = Path(package)
    if (root / "manifest.json").is_symlink():
        raise ValueError("manifest symlink refused")
    manifest = json.loads((root / "manifest.json").read_text())
    if set(manifest["files"]) != PAYLOAD:
        raise ValueError("exact stability payload required")
    if any(p.is_symlink() for p in root.iterdir()) or {
        p.name for p in root.iterdir()
    } != PAYLOAD | {"manifest.json"}:
        raise ValueError("unexpected file or symlink in stability package")
    for name, digest in manifest["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size > 64 * 1024**2 or sha(path) != digest:
            raise ValueError("stability payload changed or exceeds size limit")
    model = json.loads((root / "model.json").read_text())
    if (
        model["schema"] != "minimol_stability_portable_v1"
        or model["runtime_sha256"] != runtime_hashes()
    ):
        raise ValueError("portable stability runtime changed")
    if (
        model["seeds"] != [11, 29, 47]
        or model["parameters"] != 95837
        or model["reference_length_range"] != [37, 72]
        or model["max_substitutions"] != 2
    ):
        raise ValueError("fixed evaluated stability contract required")
    if not np.isfinite(model["scale"]) or model["scale"] <= 0:
        raise ValueError("finite positive TRAIN scale required")
    quality = json.loads((root / "quality.json").read_text())
    verification = json.loads((root / "verification.json").read_text())
    if (
        not quality["test_now_consumed"]
        or not quality["test_assessed"]
        or verification["status"] != "PASS"
        or verification["assessment_sha256"] != sha(root / "quality.json")
        or model["assessment_sha256"] != sha(root / "quality.json")
    ):
        raise ValueError("verified consumed TEST quality receipt required")
    return root, model, quality


def inspect(package):
    _, model, quality = load(package)
    return dict(
        model_id=model["id"],
        status="LOCAL_EVALUATED_RESEARCH_CANDIDATE",
        parameters=model["parameters"],
        composition="3x31745 neural +602 shared Ridge",
        input=dict(
            fields=["id", "reference", "variant"],
            reference_length_range=[37, 72],
            max_substitutions=2,
            max_records=4096,
        ),
        units=model["units"],
        test_assessed=True,
        test_now_consumed=True,
        test_proteins=quality["proteins"],
        test_rows=quality["rows"],
        metrics={
            k: {m: v[m] for m in ["macro_mae", "macro_spearman"]}
            for k, v in quality["reports"].items()
        },
        limitations=model["limitations"],
        weights_license="Apache-2.0",
        source_notice="SOURCE_NOTICE.md",
        dependencies=["numpy", "torch"],
        network_required=False,
        training_data_required=False,
    )


def verify(package):
    import torch

    from minimol.stability_candidates import additive_network

    root, model, _ = load(package)
    total = 602
    for seed in model["seeds"]:
        net = additive_network()
        net.load_state_dict(
            torch.load(root / f"additive_seed{seed}.pt", map_location="cpu", weights_only=True)
        )
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError("nonfinite neural weights")
        total += sum(p.numel() for p in net.parameters())
    with np.load(root / "ridge.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != {"coefficient", "intercept", "mean", "scale"}:
            raise ValueError("portable Ridge arrays required")
        if (
            any(arrays[k].shape != (601,) for k in ["coefficient", "mean", "scale"])
            or arrays["intercept"].size != 1
        ):
            raise ValueError("Ridge parameter shapes differ")
        if not all(np.isfinite(arrays[k]).all() for k in arrays.files) or np.any(
            arrays["scale"] <= 0
        ):
            raise ValueError("finite Ridge arrays and positive scales required")
    if total != model["parameters"]:
        raise ValueError("measured parameter count differs")
    return dict(
        status="PASS",
        parameters=total,
        neural_models=3,
        linear_models=1,
        test_now_consumed=True,
        training_data_required=False,
    )


def predict(package, records):
    import torch

    from minimol.fluoro_model import feature
    from minimol.fluoro_projection import physical
    from minimol.stability_candidates import additive_network, site_features

    root, model, _ = load(package)
    if not isinstance(records, list) or not 1 <= len(records) <= 4096:
        raise ValueError("1..4096 id/reference/variant records required")
    sites = []
    masks = []
    counts = []
    dense = []
    for row in records:
        if not isinstance(row, dict) or set(row) != {"id", "reference", "variant"}:
            raise ValueError("id/reference/variant required")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("nonempty string id required")
        ref = row["reference"]
        var = row["variant"]
        if not isinstance(ref, str) or not 37 <= len(ref) <= 72:
            raise ValueError("pilot reference length37..72AA required")
        site, mask = site_features(ref, var)
        sites.append(site)
        masks.append(mask)
        counts.append(int(mask.sum()))
        dense.append(feature(ref, var))
    counts = np.array(counts)
    values = np.zeros(len(records), float)
    disagreement = [None] * len(records)
    singles = np.flatnonzero(counts == 1)
    doubles = np.flatnonzero(counts == 2)
    torch.set_num_threads(2)
    if len(singles):
        x = torch.from_numpy(np.stack(sites)[singles])
        mask = torch.from_numpy(np.stack(masks)[singles])
        outputs = []
        for seed in model["seeds"]:
            net = additive_network().eval()
            net.load_state_dict(
                torch.load(root / f"additive_seed{seed}.pt", map_location="cpu", weights_only=True)
            )
            with torch.inference_mode():
                outputs.append(net(x, mask).numpy() * model["scale"])
        outputs = np.stack(outputs)
        values[singles] = outputs.mean(0)
        for i, value in zip(singles, outputs.std(0), strict=True):
            disagreement[i] = float(value)
    if len(doubles):
        x = physical(np.stack(dense)[doubles])
        with np.load(root / "ridge.npz", allow_pickle=False) as a:
            z = (x - a["mean"]) / a["scale"]
            values[doubles] = (z @ a["coefficient"] + a["intercept"].item()).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite stability prediction")
    return [
        dict(
            id=row["id"],
            stability_score=float(values[i]),
            mutation_count=int(counts[i]),
            branch="wt_zero" if counts[i] == 0 else "additive_mean" if counts[i] == 1 else "ridge",
            seed_disagreement=disagreement[i],
            disagreement_is_calibrated_uncertainty=False,
            model_parameters=95837,
            evaluated_parameters=0 if counts[i] == 0 else 95235 if counts[i] == 1 else 602,
            units=model["units"],
            model_id=model["id"],
            research_only=True,
            test_assessed=True,
            test_now_consumed=True,
            quality_receipt_sha256=model["assessment_sha256"],
            quality_scope=model["limitations"],
            public_upload=False,
        )
        for i, row in enumerate(records)
    ]


def rank(package, records):
    predictions = predict(package, records)
    if len({r["reference"] for r in records}) != 1:
        raise ValueError("rank variants of one explicit reference at a time")
    order = sorted(range(len(predictions)), key=lambda i: (-predictions[i]["stability_score"], i))
    return [
        dict(**predictions[i], rank=position + 1, input_index=i) for position, i in enumerate(order)
    ]


def examples():
    ref = "ACDEFGHIKLMNPQRSTVWY" * 2
    return [
        dict(id="synthetic-wt", reference=ref, variant=ref),
        dict(id="synthetic-single", reference=ref, variant="V" + ref[1:]),
        dict(id="synthetic-double", reference=ref, variant="VY" + ref[2:]),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ["inspect", "verify", "predict", "rank", "examples"]:
        p = commands.add_parser(name)
        if name != "examples":
            p.add_argument("--package", required=True)
        if name in {"predict", "rank"}:
            p.add_argument("--input", required=True)
        p.add_argument("--out")
    args = parser.parse_args(argv)
    try:
        if args.out and Path(args.out).exists():
            raise FileExistsError("output already exists")
        if args.action == "examples":
            result = examples()
        elif args.action in {"inspect", "verify"}:
            result = (inspect if args.action == "inspect" else verify)(args.package)
        else:
            records = json.loads(Path(args.input).read_text())
            result = (predict if args.action == "predict" else rank)(args.package, records)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.out:
            with Path(args.out).open("x") as stream:
                stream.write(payload)
        else:
            print(payload, end="")
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
