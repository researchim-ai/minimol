"""Bounded chromosome-I full gene benchmark using the unmodified local Carbon decoder."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmark_carbon_cds_v1 import sha, write

from minimol.research_cds_data import fasta

CONTIG = "NC_001133.9"
MODEL = Path("/home/user/workspace/models/Carbon-A-1.2B")


def records(text):
    header, parts = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(parts)
            header, parts = line, []
        elif line.strip():
            parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts)


def prepare(out):
    root = Path(out).resolve()
    original = Path("data/raw/carbon_yeast_eval_v1")
    extra = Path("data/raw/carbon_yeast_gene_eval_v1")
    expected = {
        original
        / "GCF_000146045.2_R64_genomic.fna": "fe42735d3e6242f8c40b457a232940e34ef15eb4502717e54a34ed118face4c1",
        original
        / "genomic.gff": "b96a0c177bad15c7d81147178aab28a4ba8535e5ebdca0d7ac04604321645abc",
        extra
        / "cds_from_genomic.fna": "aeddec6b17664a18f59802f286c11be83ed873120cbda40f6c390800a5cc17de",
        extra
        / "sequence_report.jsonl": "92e05f8b589c1a8603b65639a269bbbb960f2b822376bf692941b7852c0c1f34",
    }
    if any(sha(p) != v for p, v in expected.items()):
        raise ValueError("reference bytes changed")
    root.mkdir(parents=True, exist_ok=False)
    (root / "input").mkdir()
    (root / "reference").mkdir()
    content = (original / "GCF_000146045.2_R64_genomic.fna").read_text()
    seq = fasta("\n".join(x if x.startswith(">") else x.upper() for x in content.splitlines()))[
        CONTIG
    ]
    (root / "input/chromosomeI.fna").write_text(
        f">{CONTIG}\n" + "\n".join(seq[i : i + 80] for i in range(0, len(seq), 80)) + "\n"
    )
    gff = ["##gff-version 3"] + [
        x
        for x in (original / "genomic.gff").read_text().splitlines()
        if x.startswith(CONTIG + "\t")
    ]
    (root / "reference/genomic.gff").write_text("\n".join(gff) + "\n")
    cds = [
        f"{h}\n{s}\n"
        for h, s in records((extra / "cds_from_genomic.fna").read_text())
        if h.startswith(f">lcl|{CONTIG}_cds_")
    ]
    if not cds:
        raise ValueError("reference CDS records required")
    (root / "reference/cds_from_genomic.fna").write_text("".join(cds))
    sr = [
        x
        for x in (extra / "sequence_report.jsonl").read_text().splitlines()
        if json.loads(x).get("refseqAccession") == CONTIG
    ]
    if len(sr) != 1:
        raise ValueError("exact selected chromosome report required")
    (root / "reference/sequence_report.jsonl").write_text(sr[0] + "\n")
    shutil.copytree(
        MODEL / "annotation_pipeline",
        root / "vendor",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    files = {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}
    own = Path("src/minimol/cds_tiling.py")
    write(
        root / "protocol.json",
        dict(
            schema="minimol_full_gene_pipeline_v1",
            contig=CONTIG,
            bases=len(seq),
            reference_cds_records=len(cds),
            files=files,
            runner_sha256=sha(__file__),
            tiling_sha256=sha(own),
            model_weights_sha256="5e0a58184ac94be5c729b3d94464bb5fd400340c6ab4d2c63f4a3b97a850f71c",
            own_runs={
                str(Path(f"artifacts/cds_reference_v1/seed{s}/model.pt").resolve()): sha(
                    f"artifacts/cds_reference_v1/seed{s}/model.pt"
                )
                for s in [11, 29, 47]
            },
            wall_budget_seconds=600,
            decoder="unchanged Carbon-A transition+CPU Viterbi+confidence networks",
            confidence_thresholds=[0.1, 0.0],
            attention="SDPA, not author's reported FA2",
            scope="Public eval/seen single-chromosome diagnostic; compact bacterial head with author decoder is hybrid, not own end-to-end gene model; no independent superiority",
            publication=False,
            new_training=False,
        ),
    )


def check(root):
    root = Path(root).resolve()
    p = json.loads((root / "protocol.json").read_text())
    if p["runner_sha256"] != sha(__file__) or p["tiling_sha256"] != sha(
        "src/minimol/cds_tiling.py"
    ):
        raise ValueError("protocol code changed")
    for name, digest in p["files"].items():
        if sha(root / name) != digest:
            raise ValueError("pipeline/source bytes changed")
    if sha(MODEL / "model.safetensors") != p["model_weights_sha256"]:
        raise ValueError("model changed")
    for name, digest in p["own_runs"].items():
        if sha(name) != digest:
            raise ValueError("own weights changed")
    return root, p


def run(root):
    import torch

    root, p = check(root)
    if not torch.cuda.is_available():
        raise ValueError("host-capable GPU context required")
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise ValueError("GPU admission requires12GiB free")
    write(
        root / "started.json",
        dict(started_unix=time.time(), gpu=torch.cuda.get_device_name(), budget_seconds=600),
    )
    started = time.monotonic()
    env = os.environ.copy()
    env.update(
        PATH=str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_MODULES_CACHE=str(root / "hf_modules"),
        TORCH_EXTENSIONS_DIR=str(root / "extensions"),
        NUMBA_CACHE_DIR=str(root / "numba_cache"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        MAX_JOBS="2",
    )
    env["PYTHONPATH"] = str(Path("src").resolve())
    jobs = []

    def invoke(name, args):
        remaining = 600 - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("stage budget exhausted")
        tick = time.monotonic()
        with (
            (root / f"{name}.stdout.log").open("x") as out,
            (root / f"{name}.stderr.log").open("x") as err,
        ):
            result = subprocess.run(
                args, cwd=root, env=env, stdout=out, stderr=err, timeout=min(240, remaining)
            )
        job = dict(
            name=name, args=args, seconds=time.monotonic() - tick, exit_code=result.returncode
        )
        jobs.append(job)
        write(root / f"{name}.execution.json", job)
        if result.returncode:
            raise RuntimeError(f"{name} failed; preserve logs")

    pipeline = root / "vendor"
    try:
        invoke(
            "carbon_pipeline",
            [
                "bash",
                str(pipeline / "run_annotation.sh"),
                "--input",
                str(root / "input/chromosomeI.fna"),
                "--model",
                str(MODEL),
                "--output-dir",
                str(root / "carbon"),
                "--accession",
                "chromosomeI",
                "--gpu-count",
                "1",
                "--batch-size",
                "1",
                "--dispatch-chunk-size",
                "1",
                "--attn-implementation",
                "sdpa",
                "--viterbi-backend",
                "cpu",
                "--device",
                "cuda",
            ],
        )
        invoke(
            "compact_tracks",
            [sys.executable, str(Path(__file__).resolve()), "tracks", "--root", str(root)],
        )
        invoke(
            "compact_decode",
            [
                sys.executable,
                str(pipeline / "src/post_processing.py"),
                "--input",
                str(root / "hybrid/tracks.raw_probs.parquet"),
                "--output",
                str(root / "hybrid/prediction"),
                "--viterbi_backend",
                "cpu",
                "--codon_table",
                str(pipeline / "codon_tables/standard.json"),
                "--device",
                "cuda",
            ],
        )
        for name in ["carbon", "hybrid"]:
            if (root / (name + "_WARNING")).exists():
                raise ValueError("author pipeline flagged codon-table mismatch")
            for threshold in [0.1, 0.0]:
                invoke(
                    f"{name}_eval_{threshold}",
                    [
                        sys.executable,
                        str(pipeline / "src/evaluation.py"),
                        "--pred",
                        str(root / name / "prediction"),
                        "--genome_dir",
                        str(root / "reference"),
                        "--codon-table",
                        str(pipeline / "codon_tables/standard.json"),
                        "--confidence-threshold",
                        str(threshold),
                        "--output-json",
                        str(root / name / f"metrics_{threshold}.json"),
                    ],
                )
        write(
            root / "report.json",
            dict(
                status="COMPLETE_FULL_CHROMOSOME_GENE_PIPELINES",
                jobs=jobs,
                wall_seconds=time.monotonic() - started,
                protocol_sha256=sha(root / "protocol.json"),
                scope=p["scope"],
                new_training=False,
            ),
        )
    except Exception as e:
        write(
            root / "failure.json",
            dict(
                status="FAILED",
                error_type=type(e).__name__,
                error=str(e),
                jobs=jobs,
                seconds=time.monotonic() - started,
            ),
        )
        raise


def tracks(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from minimol.cds_tiling import predict

    root, p = check(root)
    out = root / "hybrid"
    out.mkdir(exist_ok=False)
    seq = fasta((root / "input/chromosomeI.fna").read_text())[CONTIG]
    torch.set_num_threads(2)
    tick = time.monotonic()
    value, info = predict(seq, [str(Path(k).parent) for k in p["own_runs"]], "cuda")
    table = pa.table(
        dict(
            record_name=[CONTIG],
            sequence=[seq],
            pred_prob_positive_strand_cds=[value[0].tolist()],
            pred_prob_negative_strand_cds=[value[1].tolist()],
        )
    )
    pq.write_table(table, out / "tracks.raw_probs.parquet", compression="zstd")
    write(
        out / "tracks.json",
        dict(
            seconds=time.monotonic() - tick,
            tiling=info,
            sha256=sha(out / "tracks.raw_probs.parquet"),
            labels_decoded=False,
            scope="frozen own CDS head only; downstream transition/confidence/decoder are Carbon-A components",
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["prepare", "run", "tracks"])
    a.add_argument("--root", required=True)
    v = a.parse_args()
    if v.action == "prepare":
        prepare(v.root)
    elif v.action == "run":
        run(v.root)
    else:
        tracks(v.root)
