"""Export frozen own RNA weights into a local inference-only portable bundle."""

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path

import torch

from minimol import rna_inference as inference
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path


def export(config, out):
    # Training artifacts are checked only at export, never required for serving.
    from minimol import research_rna_compact_ensemble as frozen

    config = read_json(config)
    if config.get("schema") != "minimol_rna_bundle_export_v1":
        raise ValueError("unsupported bundle export config")
    members = config["members"]
    if [m["seed"] for m in members] not in [[11], [11, 29, 47]]:
        raise ValueError("fixed seed11 single or11/29/47 ensemble required")
    torch.set_num_threads(2)
    loaded = [frozen.load_member(m) for m in members]
    if any(
        r["family"] != "gated63k" or r["seed"] != m["seed"] or r["parameters"] != 62753
        for m, (_, _, r) in zip(members, loaded, strict=True)
    ):
        raise ValueError("complete fixed own gated63k candidates required")
    stats = loaded[0][1]
    if any(s != stats for _, s, _ in loaded):
        raise ValueError("identical TRAIN normalization required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    shutil.copyfile(inference.__file__, out / "inference.py")
    write_json(out / "normalization.json", stats)
    for i, member in enumerate(members):
        source = workspace_path(member["path"], "artifacts")
        shutil.copyfile(source / "model.pt", out / f"member_{i}.pt")
    files = {p.name: inference.sha256(p) for p in out.iterdir()}
    manifest = dict(
        schema="minimol_rna_inference_bundle_v1",
        family="gated63k",
        assay_id=inference.ASSAY,
        parameters=62753 * len(members),
        weights=[1 / len(members)] * len(members),
        members=[dict(seed=m["seed"], report_sha256=m["report_sha256"]) for m in members],
        files=files,
        rights="LOCAL_USE",
        publication=False,
        scope="Own frozen weights;HEK293T/eGFP MRL only,chemistry inferred;no independent/SOTA/clinical claim",
        input="directional uppercase ACGT25..100;explicit matching assay_id",
        units="ribosomes_per_mRNA",
        exporter_sha256=inference.sha256(__file__),
        training_artifacts_required_at_inference=False,
    )
    write_json(out / "manifest.json", manifest)
    # All lengths and channels, generated fixtures only; no assessment targets opened.
    sequences = [
        ("ACGT"[(n + k) % 4 :] + "ACGT" * 26)[:n] for n in range(25, 101) for k in range(4)
    ]
    x, mask = frozen.models.tensors(sequences, "cpu")
    expected = torch.tensor(
        [frozen.models.outputs(m, x, mask, s).tolist() for m, s, _ in loaded], dtype=torch.float64
    ).mean(0)
    actual = torch.tensor(
        [
            r["prediction"]
            for r in inference.predict(
                out, [dict(sequence=s, assay_id=inference.ASSAY) for s in sequences]
            )
        ],
        dtype=torch.float64,
    )
    error = float((actual - expected).abs().max())
    if error > 1e-5:
        raise ValueError("portable inference parity failed")
    return dict(
        status="EXPORTED_LOCAL_INFERENCE_ONLY",
        bundle=str(out),
        manifest_sha256=inference.sha256(out / "manifest.json"),
        parameters=manifest["parameters"],
        synthetic_parity_records=len(sequences),
        max_absolute_error=error,
        training_labels_read=False,
        evaluation_labels_read=False,
        publication=False,
    )


def verify(bundle):
    _, _, manifest = inference.load(bundle)
    return dict(
        status="VERIFIED_INFERENCE_ONLY",
        parameters=manifest["parameters"],
        manifest_sha256=inference.sha256(Path(bundle) / "manifest.json"),
        training_artifacts_required=False,
        publication=False,
    )


def benchmark(bundle, out):
    torch.set_num_threads(2)
    loaded, stats, manifest = inference.load(bundle)
    timing = []
    for batch in [1, 32, 128]:
        records = [
            dict(sequence=("ACGT" * 25)[: 25 + (i % 76)], assay_id=inference.ASSAY)
            for i in range(batch)
        ]
        for _ in range(2):
            inference.predict_loaded(loaded, stats, records)
        seconds = []
        for _ in range(10):
            started = time.perf_counter()
            inference.predict_loaded(loaded, stats, records)
            seconds.append(time.perf_counter() - started)
        timing.append(
            dict(
                batch=batch,
                repeats=10,
                median_seconds=statistics.median(seconds),
                max_seconds=max(seconds),
                includes_encoding=True,
                includes_model_loading=False,
            )
        )
    result = dict(
        schema="minimol_rna_inference_cpu_benchmark_v1",
        device="cpu",
        threads=2,
        parameters=manifest["parameters"],
        torch_version=str(torch.__version__),
        bundle_bytes=sum(p.stat().st_size for p in Path(bundle).iterdir()),
        timings=timing,
        synthetic_inputs=True,
        quality_evaluation=False,
        manifest_sha256=inference.sha256(Path(bundle) / "manifest.json"),
    )
    write_json(cache_destination(out, "artifacts"), result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("config")
    e.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("bundle")
    b = sub.add_parser("benchmark")
    b.add_argument("bundle")
    b.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        result = (
            export(args.config, args.out)
            if args.command == "export"
            else benchmark(args.bundle, args.out)
            if args.command == "benchmark"
            else verify(args.bundle)
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        p.exit(2, f"rna-bundle: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
