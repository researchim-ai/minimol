"""Score retained gene predictions, including an explicitly warning-flagged hybrid."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import benchmark_carbon_gene_pipeline_v1 as base
from benchmark_carbon_cds_v1 import sha, write


def assess(root, out):
    os.chdir(Path(__file__).resolve().parents[1])
    root, p = base.check(root)
    if p["resume_runner_sha256"] != sha("scripts/benchmark_carbon_gene_pipeline_v2.py"):
        raise ValueError("resume code changed")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    inventories = {}
    for model, directory in [
        ("carbon", root / "carbon"),
        ("compact_hybrid", root / "hybrid_WARNING"),
    ]:
        if not (directory / "prediction.gff").exists():
            raise ValueError("complete preserved gene predictions required")
        inventories[model] = {
            f.name: sha(f) for f in directory.iterdir() if f.suffix in {".gff", ".fna", ".faa"}
        }
        results[model] = {}
        for threshold in [0.1, 0.0]:
            target = out / f"{model}_{threshold}.json"
            args = [
                sys.executable,
                str(root / "vendor/src/evaluation.py"),
                "--pred",
                str(directory / "prediction"),
                "--genome_dir",
                str(root / "reference"),
                "--codon-table",
                str(root / "vendor/codon_tables/standard.json"),
                "--confidence-threshold",
                str(threshold),
                "--output-json",
                str(target),
            ]
            completed = subprocess.run(args, capture_output=True, text=True, timeout=30)
            (out / f"{model}_{threshold}.stdout.log").write_text(completed.stdout)
            (out / f"{model}_{threshold}.stderr.log").write_text(completed.stderr)
            if completed.returncode:
                raise ValueError("author evaluator failed")
            results[model][str(threshold)] = json.loads(target.read_text())["metrics"]
            if (
                model == "carbon"
                and results[model][str(threshold)]
                != json.loads((root / f"carbon/metrics_{threshold}.json").read_text())["metrics"]
            ):
                raise ValueError("author metric replay mismatch")
    warning = (root / "WARNINGS.txt").read_text()
    if not warning.strip():
        raise ValueError("retain actual hybrid warning evidence")
    report = dict(
        status="COMPLETE_NEGATIVE_COMPACT_HYBRID_WITH_WARNING_RETAINED",
        metrics=results,
        prediction_files=inventories,
        protocol_sha256=sha(root / "protocol.json"),
        runner_sha256=sha(__file__),
        reference_genes=results["carbon"]["0.0"]["reference_genes"],
        bases=p["bases"],
        contig=p["contig"],
        actual_viterbi_backend="author Numba reference; nativeCPU extension GLIBCXX incompatibility retained in v1 logs",
        hybrid_native_pipeline_gate_pass=False,
        hybrid_warning=warning,
        warning_interpretation="Author low-confidence heuristic flagged this bacterial-head/eukaryotic-decoder hybrid. No inference of a wrong standard nuclear genetic code is warranted from this result alone; no codon table/threshold tuning performed.",
        new_training=False,
        own_end_to_end_gene_model=False,
        full_assembly=False,
        independent_superiority=False,
        scope=p["scope"],
    )
    write(out / "report.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = assess(a.root, a.out)
    print(
        json.dumps(
            {
                k: {
                    t: {
                        n: v[n]
                        for n in [
                            "gene_f1",
                            "exon_f1",
                            "nucleotide_f1",
                            "predicted_genes",
                            "reference_genes",
                        ]
                    }
                    for t, v in values.items()
                }
                for k, values in r["metrics"].items()
            },
            indent=2,
        )
    )
