"""Bounded, provenance-bound Carbon training adapters; no fitting or evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

from minimol.agent_rna import sha


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def carbon_row(row):
    sequence = row["sequence"]
    if not isinstance(sequence, str) or len(sequence) != 98304 or set(sequence) - set("ACGTN"):
        raise ValueError("full98304bp uppercase ACGTN source window required")
    raw = np.array([row["label+"], row["label-"]])
    if raw.shape != (2, 98304) or not np.isin(raw, [-1, 0, 1]).all():
        raise ValueError("aligned signed binary label tracks required")
    if (
        isinstance(row["start"], bool)
        or not isinstance(row["start"], int)
        or not isinstance(row["end"], int)
        or row["end"] - row["start"] != 98304
        or row["start"] < 0
    ):
        raise ValueError("exact half-open source coordinates required")
    if not isinstance(row["record_id"], str) or not row["record_id"].strip():
        raise ValueError("source record identity required")
    taxonomy = row["taxaonomy"]  # The publisher's column is spelled this way.
    if (
        not isinstance(taxonomy, list)
        or not taxonomy
        or not all(isinstance(x, str) for x in taxonomy)
    ):
        raise ValueError("source taxonomy required")
    binary = (raw != 0).astype(np.uint8)
    # Cross-check the signed-code interpretation against a second source field;
    # do not confuse minus-one with a train-loss ignore index.
    if (
        not np.isfinite(row["gene_ratio"])
        or abs(float(binary.sum() / 98304) - row["gene_ratio"]) > 1e-10
    ):
        raise ValueError("nonzero CDS conversion disagrees with publisher gene_ratio")
    lookup = np.zeros(256, np.uint8)
    lookup[np.frombuffer(b"ACGTN", dtype=np.uint8)] = np.arange(5)
    codes = lookup[np.frombuffer(sequence.encode(), dtype=np.uint8)]
    metadata = {
        k: row[k] for k in ["record_id", "start", "end", "taxaonomy", "topology", "mol_type"]
    }
    return codes, raw.astype(np.int8), binary, metadata


def sft_row(row):
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("nonempty complete conversation required")
    for turn in messages:
        if (
            not isinstance(turn, dict)
            or set(turn) != {"role", "content"}
            or turn["role"] not in {"system", "user", "assistant"}
            or not isinstance(turn["content"], str)
            or not turn["content"].strip()
        ):
            raise ValueError("supported nonempty text conversation turns required")
    if not any(t["role"] == "assistant" for t in messages):
        raise ValueError("assistant supervision required")
    if row["domain"] != "sequence_analysis" or not isinstance(row["chat_template_kwargs"], dict):
        raise ValueError("preserve declared sequence-analysis domain and template kwargs")
    return dict(
        messages=messages, chat_template_kwargs=row["chat_template_kwargs"], domain=row["domain"]
    )


def export(kind, source, out, max_rows=32):
    if (
        kind not in {"carbon_a", "finedna"}
        or isinstance(max_rows, bool)
        or not 1 <= max_rows <= 128
    ):
        raise ValueError("supported kind and row bound1..128 required")
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError("preserve previous prepared data")
    f = pq.ParquetFile(source)
    columns = (
        [
            "record_id",
            "mol_type",
            "topology",
            "taxaonomy",
            "sequence",
            "label+",
            "label-",
            "gene_ratio",
            "start",
            "end",
        ]
        if kind == "carbon_a"
        else ["messages", "chat_template_kwargs", "domain"]
    )
    if set(columns) - set(f.schema_arrow.names):
        raise ValueError("publisher Parquet schema differs")
    codes, raw, binary, metadata, sft = [], [], [], [], []
    for batch in f.iter_batches(batch_size=min(8, max_rows), columns=columns):
        for row in batch.to_pylist():
            if kind == "carbon_a":
                c, r, b, m = carbon_row(row)
                codes.append(c)
                raw.append(r)
                binary.append(b)
                metadata.append(m)
            else:
                sft.append(sft_row(row))
            if len(metadata) + len(sft) == max_rows:
                break
        if len(metadata) + len(sft) == max_rows:
            break
    count = len(metadata) + len(sft)
    if not count:
        raise ValueError("nonempty training file required")
    out.mkdir(parents=True, exist_ok=False)
    if kind == "carbon_a":
        np.savez_compressed(
            out / "train.npz",
            codes=np.stack(codes),
            labels_raw=np.stack(raw),
            labels_binary=np.stack(binary),
        )
        write(out / "rows.json", metadata)
        details = dict(
            raw_label_codes=sorted(int(v) for v in np.unique(raw)),
            normalization="raw!=0; strand order plus,minus; checked against publisher gene_ratio",
            distinct_contigs=len({x["record_id"] for x in metadata}),
            has_taxonomy=True,
            has_assembly_ids=False,
            has_gene_transcript_phase_paths=False,
            structural_training_ready=False,
            automatic_validation_split=False,
            intended_use="binary CDS TRAIN warmup; assembly provenance and separate validation still required",
        )
    else:
        with (out / "train.jsonl").open("x") as h:
            for row in sft:
                h.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        details = dict(
            role_counts=dict(Counter(t["role"] for r in sft for t in r["messages"])),
            assistant_turns=sum(t["role"] == "assistant" for r in sft for t in r["messages"]),
            template_kwargs_preserved=True,
            intended_use="completion-only SFT with the chosen tokenizer; no measured biological accuracy claim",
        )
    report = dict(
        schema="minimol_carbon_training_export_v1",
        kind=kind,
        status="COMPLETE_BOUNDED_TRAIN_EXPORT",
        source_sha256=sha(source),
        source_rows=f.metadata.num_rows,
        selected_first_train_rows=count,
        numerical_training_performed=False,
        independent_test_created=False,
        output_sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()},
        details=details,
    )
    write(out / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", required=True)
    p.add_argument("--kind", choices=["carbon_a", "finedna"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-rows", type=int, default=32)
    a = p.parse_args(argv)
    receipt = json.loads(Path(a.receipt).read_text())
    if receipt.get("train_only") is not True:
        p.error("explicit TRAIN-only acquisition receipt required")
    filename = (
        "carbon_a_fungi.parquet" if a.kind == "carbon_a" else "finedna_sequence_analysis.parquet"
    )
    choices = [r for r in receipt["files"] if r["name"] == filename]
    if len(choices) != 1:
        p.error("exact recorded training asset required")
    item = choices[0]
    remote = urlparse(item["url"])
    if remote.scheme != "https" or remote.netloc != "huggingface.co":
        p.error("recorded official source required")
    path = item["upstream_path"]
    prefix = "train/fungi/" if a.kind == "carbon_a" else "sft/sequence_analysis/train-"
    if not path.startswith(prefix) or "/eval/" in remote.path or "/test/" in remote.path:
        p.error("TRAIN assets only")
    source = Path(item["path"])
    if source.stat().st_size != item["bytes"] or sha(source) != item["sha256"]:
        p.error("training source checksum mismatch")
    result = export(a.kind, source, a.out, a.max_rows)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
