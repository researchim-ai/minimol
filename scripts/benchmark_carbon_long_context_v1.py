"""Frozen 98,304bp context check on the same consumed yeast evaluation cores."""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
from benchmark_carbon_cds_v1 import sha, write

from minimol.research_cds_data import fasta

WIDTH, OFFSET, CORE = 98304, 48642, 1020


def prepare(short_root, genome, out):
    short_root, genome, out = Path(short_root).resolve(), Path(genome).resolve(), Path(out)
    p = json.loads((short_root / "protocol.json").read_text())
    if sha(genome) != p["source_genome_sha256"][genome.name]:
        raise ValueError("exact previous reference genome required")
    if sha(short_root / "inputs.npz") != p["inputs_sha256"]:
        raise ValueError("short inputs changed")
    selection = short_root.parent / "candidate-input-selection.json"
    if sha(selection) != p["candidate_selection_sha256"]:
        raise ValueError("original input coordinates changed")
    candidates = json.loads(selection.read_text())["rows"]
    with np.load(short_root / "inputs.npz", allow_pickle=False) as d:
        rows, cores = d["row_indices"], d["codes"]
    content = genome.read_text()
    records = fasta(
        "\n".join(line if line.startswith(">") else line.upper() for line in content.splitlines())
    )
    inputs, metadata = [], []
    for row, core in zip(rows, cores, strict=True):
        c = candidates[int(row)]
        start = c["start_zero_based"] - OFFSET
        seq = records[c["contig"]]
        text = seq[start : start + WIDTH] if start >= 0 else ""
        if len(text) != WIDTH or set(text) - set("ACGT"):
            raise ValueError(
                "full canonical long context required; no padding or target-based replacement"
            )
        value = np.frombuffer(text.encode(), dtype=np.uint8)
        lookup = np.zeros(256, np.uint8)
        lookup[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.arange(4)
        codes = lookup[value]
        if not np.array_equal(codes[OFFSET : OFFSET + CORE], core):
            raise ValueError("long/short biological core alignment differs")
        inputs.append(codes)
        metadata.append(dict(contig=c["contig"], start_zero_based=start, core_offset=OFFSET))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "inputs.npz", codes=np.asarray(inputs), row_indices=rows)
    write(
        out / "protocol.json",
        dict(
            schema="minimol_carbon_long_context_v1",
            runner_sha256=sha(__file__),
            inputs_sha256=sha(out / "inputs.npz"),
            short_root=str(short_root),
            short_protocol_sha256=sha(short_root / "protocol.json"),
            source_genome=str(genome),
            source_genome_sha256=sha(genome),
            width=WIDTH,
            core_width=CORE,
            core_offset=OFFSET,
            rows=metadata,
            device="cuda:0 via CUDA_VISIBLE_DEVICES",
            wall_cap_seconds=420,
            threshold=0.5,
            calibration=False,
            fitting=False,
            scope="Post-assessment context diagnostic on same consumed author yeast cores; no new independent test, no gene decoding",
        ),
    )


def checked(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    if p["runner_sha256"] != sha(__file__) or p["inputs_sha256"] != sha(root / "inputs.npz"):
        raise ValueError("long-context protocol/code/input changed")
    if p["short_protocol_sha256"] != sha(Path(p["short_root"]) / "protocol.json"):
        raise ValueError("short-context protocol changed")
    return root, p


def run(root, kind, model_path):
    import torch

    root, p = checked(root)
    if not torch.cuda.is_available():
        raise ValueError("GPU not exposed in this execution context; use host-capable execution")
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise ValueError("admission requires12GiB free on selected GPU")
    out = root / kind
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(11)
    torch.cuda.reset_peak_memory_stats()

    def timeout(*_):
        raise TimeoutError("420second worker budget exhausted")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(420)
    try:
        codes = np.load(root / "inputs.npz", allow_pickle=False)["codes"]
        if kind == "minimol":
            from minimol.research_cds_reference import probability, runtime

            predictions = []
            inventory = {}
            for seed in [11, 29, 47]:
                path = Path(model_path) / f"seed{seed}"
                m, _ = runtime(path)
                inventory[str(path / "model.pt")] = sha(path / "model.pt")
                m.to("cuda")
                # Bound long inputs to one record per forward, regardless of the
                # old helper's short-window batch size.
                values = [
                    probability(m, row[None], "cuda")[:, :, OFFSET : OFFSET + CORE] for row in codes
                ]
                predictions.append(np.concatenate(values))
                del m
            predictions = np.mean(predictions, axis=0)
        else:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            from transformers import AutoModelForTokenClassification, AutoTokenizer

            model_path = Path(model_path)
            inventory = {
                f.name: sha(f)
                for f in model_path.iterdir()
                if f.is_file() and f.suffix in {".safetensors", ".py", ".json", ".txt"}
            }
            write(out / "model_inventory.json", inventory)
            old = json.loads((Path(p["short_root"]) / "carbon_a/model_inventory.json").read_text())
            if any(inventory.get(k) != v for k, v in old.items()):
                raise ValueError("Carbon-A bytes differ from short-context run")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True
            )
            m = (
                AutoModelForTokenClassification.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
                .to("cuda")
                .eval()
            )
            predictions = []
            for i, row in enumerate(codes):
                text = "".join("ACGT"[int(c)] for c in row)
                ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")[
                    "input_ids"
                ].to("cuda")
                if ids.shape != (1, 16384) or (ids < 32).any():
                    raise ValueError("exact16,384 canonical six-mers required")
                # Reject quadratic math attention fallback for98kb contexts.
                with (
                    torch.inference_mode(),
                    sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
                ):
                    logits = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                    if logits.shape != (1, WIDTH * 2, 2):
                        raise ValueError("native two-strand nucleotide layout required")
                    values = (
                        logits.reshape(1, 2, WIDTH, 2)[:, :, OFFSET : OFFSET + CORE]
                        .float()
                        .softmax(-1)[0, :, :, 1]
                    )
                    predictions.append(values.cpu().numpy())
                write(
                    out / f"progress-{i + 1}.json",
                    dict(rows=i + 1, seconds=time.monotonic() - tick),
                )
            predictions = np.asarray(predictions)
        torch.cuda.synchronize()
        np.savez_compressed(out / "predictions.npz", predictions=predictions)
        write(
            out / "report.json",
            dict(
                status="COMPLETE_LONG_CONTEXT_CORE_PREDICTIONS",
                inputs_sha256=p["inputs_sha256"],
                protocol_sha256=sha(root / "protocol.json"),
                prediction_sha256=sha(out / "predictions.npz"),
                model_inventory=inventory,
                wall_seconds=time.monotonic() - tick,
                gpu=torch.cuda.get_device_name(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                device="cuda",
                targets_decoded=False,
                scope=p["scope"],
            ),
        )
    except Exception as e:
        write(
            out / "failure.json",
            dict(error_type=type(e).__name__, error=str(e), seconds=time.monotonic() - tick),
        )
        raise
    finally:
        signal.alarm(0)


def assess(root):
    from sklearn.metrics import accuracy_score, f1_score

    root, p = checked(root)
    short = Path(p["short_root"])
    sp = json.loads((short / "protocol.json").read_text())
    if sha(sp["source"]) != sp["source_sha256"]:
        raise ValueError("source reference changed")
    values, digests = {}, {}
    for name in ["minimol", "carbon_a"]:
        r = json.loads((root / name / "report.json").read_text())
        if r["protocol_sha256"] != sha(root / "protocol.json") or r["prediction_sha256"] != sha(
            root / name / "predictions.npz"
        ):
            raise ValueError("long prediction binding mismatch")
        values[name] = np.load(root / name / "predictions.npz", allow_pickle=False)["predictions"]
        digests[name] = r["prediction_sha256"]
    write(root / "assessment-lock.json", dict(predictions=digests, previously_consumed_labels=True))
    rows = np.load(root / "inputs.npz", allow_pickle=False)["row_indices"]
    with np.load(sp["source"], allow_pickle=False) as d:
        labels, mask = d["labels"][rows, :, :CORE], d["mask"][rows, :CORE]
    mask[:, -129:] = False
    valid = np.broadcast_to(mask[:, None, :], labels.shape)
    scores = {}
    for name, value in values.items():
        if (
            value.shape != labels.shape
            or not np.isfinite(value).all()
            or ((value < 0) | (value > 1)).any()
        ):
            raise ValueError("finite aligned long-context probabilities required")
        old = np.load(short / name / "predictions.npz", allow_pickle=False)["predictions"]
        scores[name] = dict(
            native_base_f1=float(f1_score(labels[valid], value[valid] >= 0.5, zero_division=0)),
            native_base_brier=float(np.mean((value[valid] - labels[valid]) ** 2)),
            point_accuracy=float(
                accuracy_score(labels[:, :, 510].reshape(-1), value[:, :, 510].reshape(-1) >= 0.5)
            ),
            long_minus_short_mean_abs_prediction_change=float(np.abs(value - old).mean()),
        )
    write(
        root / "assessment.json",
        dict(
            scores=scores,
            rows=8,
            context_bp=WIDTH,
            scored_core_bp=CORE,
            significance_claim=False,
            scope=p["scope"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "assess"])
    p.add_argument("--root", required=True)
    p.add_argument("--short-root")
    p.add_argument("--genome")
    p.add_argument("--kind", choices=["minimol", "carbon_a"])
    p.add_argument("--model")
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.short_root, a.genome, a.root)
    elif a.action == "run":
        run(a.root, a.kind, a.model)
    else:
        assess(a.root)
