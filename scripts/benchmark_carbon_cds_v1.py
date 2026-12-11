"""Bounded local native-CDS development diagnostic, not an independent leaderboard."""

import argparse
import hashlib
import json
import os
import resource
import signal
import time
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def prompt(sequence, strand):
    return (
        f"DNA sequence, shown in the reference forward orientation: <dna>{sequence}</dna>\n"
        f"Is the nucleotide at 1-based position 511 part of a protein-coding CDS on the "
        f"{strand} strand? Predict from the sequence. Answer exactly Yes or No."
    )


def prepare(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    # Never materialize labels during input-only selection.
    with np.load(data, allow_pickle=False) as d:
        codes, starts = d["codes"], d["starts"]
    selected, seen = [], set()
    for i in sorted(
        range(len(starts)), key=lambda i: hashlib.sha256(str(int(starts[i])).encode()).digest()
    ):
        group = int(starts[i]) // 32768
        if group not in seen:
            seen.add(group)
            selected.append(i)
        if len(selected) == 8:
            break
    if len(selected) != 8:
        raise ValueError("eight distinct genomic blocks required")
    np.savez_compressed(
        out / "inputs.npz",
        codes=codes[selected, :1020],
        row_indices=np.array(selected),
        starts=starts[selected],
    )
    write(
        out / "protocol.json",
        dict(
            schema="minimol_carbon_cds_diagnostic_v1",
            source=str(Path(data).resolve()),
            source_sha256=sha(data),
            inputs_sha256=sha(out / "inputs.npz"),
            runner_sha256=sha(__file__),
            rows=8,
            genomic_blocks=8,
            width=1020,
            center_index=510,
            selection="first window per32kb block in SHA256(start) order; labels not decoded",
            threshold=0.5,
            fit=False,
            calibration=False,
            split="previously used validation",
            x_scoring="conditional single-token Yes/No log odds; not calibrated event probability",
            a_scoring="native two-strand nucleotide head; no Viterbi/gene decoding",
            scope="Tiny development diagnostic; Minimol trained here, Carbon overlap unknown; no independent superiority",
            prompt_template=prompt("{sequence}", "{strand}"),
            worker_wall_cap_seconds=360,
        ),
    )


def load_protocol(root):
    p = json.loads((root / "protocol.json").read_text())
    if p["runner_sha256"] != sha(__file__) or p["inputs_sha256"] != sha(root / "inputs.npz"):
        raise ValueError("frozen diagnostic inputs/code changed")
    return p


def run(root, kind, model_path):
    import torch

    def timeout(*_):
        raise TimeoutError("bounded360second worker cap")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(360)
    torch.set_num_threads(8)
    torch.manual_seed(11)
    root = Path(root)
    p = load_protocol(root)
    out = root / kind
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    inputs = np.load(root / "inputs.npz", allow_pickle=False)["codes"]
    sequences = ["".join("ACGTN"[int(c)] for c in row) for row in inputs]
    try:
        if kind == "minimol":
            from minimol.research_cds_reference import probability, runtime

            tracks = []
            inventory = {}
            for seed in [11, 29, 47]:
                path = Path(model_path) / f"seed{seed}"
                m, _ = runtime(path)
                inventory[str(path / "model.pt")] = sha(path / "model.pt")
                tracks.append(probability(m, inputs))
            predictions = np.mean(tracks, axis=0)
            parameters = sum(x.numel() for x in m.parameters()) * 3
            loaded = time.monotonic()
        else:
            import transformers
            from transformers import (
                AutoModelForCausalLM,
                AutoModelForTokenClassification,
                AutoTokenizer,
            )

            path = Path(model_path)
            inventory = {
                f.name: sha(f)
                for f in sorted(path.iterdir())
                if f.is_file() and f.suffix in {".safetensors", ".py", ".json", ".jinja", ".txt"}
            }
            write(out / "model_inventory.json", inventory)
            tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=True
            )
            if kind == "carbon_a":
                model = AutoModelForTokenClassification.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                ).eval()
            else:
                if int(transformers.__version__.split(".")[0]) < 5:
                    raise ValueError("Carbon-X requires existing Transformers5 interpreter")
                model = AutoModelForCausalLM.from_pretrained(
                    path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
                ).eval()
            parameters = sum(x.numel() for x in model.parameters())
            loaded = time.monotonic()
            predictions = []
            if kind == "carbon_a":
                for sequence in sequences:
                    encoded = tokenizer(sequence, add_special_tokens=False, return_tensors="pt")
                    ids = encoded["input_ids"]
                    if ids.shape[1] * 6 != 1020 or (ids < 32).any():
                        raise ValueError("exact canonical six-mer coverage required")
                    with torch.inference_mode():
                        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                        if logits.shape != (1, 2040, 2):
                            raise ValueError("native two-strand base logits expected")
                        predictions.append(
                            logits.float().softmax(-1)[0, :, 1].reshape(2, 1020).numpy()
                        )
            else:
                yes, no = [tokenizer.encode(x, add_special_tokens=False) for x in ["Yes", "No"]]
                if len(yes) != 1 or len(no) != 1:
                    raise ValueError("single-token option scoring required")
                for i, sequence in enumerate(sequences):
                    row = []
                    for strand in ["positive", "negative"]:
                        text = prompt(sequence, strand)
                        encoded = tokenizer.apply_chat_template(
                            [dict(role="user", content=text)],
                            add_generation_prompt=True,
                            enable_thinking=False,
                            return_dict=True,
                            return_tensors="pt",
                        )
                        with torch.inference_mode():
                            logits = model(
                                input_ids=encoded["input_ids"],
                                attention_mask=encoded["attention_mask"],
                                use_cache=False,
                            ).logits
                            pair = logits[0, -1, [no[0], yes[0]]].float()
                            row.append(float(pair.softmax(-1)[1]))
                    predictions.append(row)
                    write(
                        out / f"progress-{i + 1}.json",
                        dict(rows=i + 1, seconds=time.monotonic() - tick),
                    )
            predictions = np.asarray(predictions)
        np.savez_compressed(out / "predictions.npz", predictions=predictions)
        write(
            out / "report.json",
            dict(
                status="COMPLETE_PREDICTIONS_BEFORE_TARGETS",
                kind=kind,
                parameters=parameters,
                device="cpu",
                dtype="BF16" if kind != "minimol" else "FP32",
                threads=8,
                load_and_inventory_seconds=loaded - tick,
                wall_seconds=time.monotonic() - tick,
                max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                inputs_sha256=p["inputs_sha256"],
                protocol_sha256=sha(root / "protocol.json"),
                prediction_sha256=sha(out / "predictions.npz"),
                model_inventory=inventory,
                targets_decoded=False,
                scope=p["scope"],
            ),
        )
    except Exception as error:
        write(
            out / "failure.json",
            dict(
                status="FAILED",
                error_type=type(error).__name__,
                error=str(error),
                wall_seconds=time.monotonic() - tick,
            ),
        )
        raise
    finally:
        signal.alarm(0)


def assess(root):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score

    root = Path(root)
    p = load_protocol(root)
    if sha(p["source"]) != p["source_sha256"]:
        raise ValueError("source changed")
    rows = np.load(root / "inputs.npz", allow_pickle=False)["row_indices"]
    predictions, receipts = {}, {}
    for name in ["minimol", "carbon_a", "carbon_x"]:
        r = root / name
        if not (r / "report.json").exists():
            continue
        m = json.loads((r / "report.json").read_text())
        if (
            m["inputs_sha256"] != p["inputs_sha256"]
            or m["protocol_sha256"] != sha(root / "protocol.json")
            or m["prediction_sha256"] != sha(r / "predictions.npz")
        ):
            raise ValueError("prediction receipt mismatch")
        predictions[name] = np.load(r / "predictions.npz", allow_pickle=False)["predictions"]
        receipts[name] = m
    if not predictions:
        raise ValueError("persist predictions before decoding validation labels")
    write(
        root / "assessment-lock.json",
        dict(
            predictions={k: v["prediction_sha256"] for k, v in receipts.items()},
            targets_previously_used_for_development=True,
        ),
    )
    with np.load(p["source"], allow_pickle=False) as d:
        labels, mask = d["labels"][rows, :, :1020], d["mask"][rows, :1020]
    mask[:, -129:] = False
    y = labels[:, :, 510].reshape(-1)
    scores = {}
    for name, value in predictions.items():
        point = value if name == "carbon_x" else value[:, :, 510]
        flat = point.reshape(-1)
        if flat.shape != y.shape or not np.isfinite(flat).all() or ((flat < 0) | (flat > 1)).any():
            raise ValueError("bounded probabilities and matching point labels required")
        score = dict(
            point_accuracy=accuracy_score(y, flat >= 0.5),
            point_balanced_accuracy=balanced_accuracy_score(y, flat >= 0.5),
            point_f1=f1_score(y, flat >= 0.5, zero_division=0),
            point_brier=float(brier_score_loss(y, flat)),
        )
        if name != "carbon_x":
            valid = np.broadcast_to(mask[:, None, :], labels.shape)
            score["native_base_brier"] = float(np.mean((value[valid] - labels[valid]) ** 2))
            score["native_base_f1"] = float(
                f1_score(labels[valid], value[valid] >= 0.5, zero_division=0)
            )
        scores[name] = score
    write(
        root / "assessment.json",
        dict(
            status="COMPLETE_TINY_VALIDATION_DIAGNOSTIC",
            scores=scores,
            rows=8,
            point_questions=16,
            positive_point_labels=int(y.sum()),
            genomic_blocks=8,
            base_labels_correlated=True,
            significance_claim=False,
            independent_quality=False,
            x_brier_is_uncalibrated_option_score=True,
            scope=p["scope"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "assess"])
    p.add_argument("--root", required=True)
    p.add_argument("--data")
    p.add_argument("--kind", choices=["minimol", "carbon_a", "carbon_x"])
    p.add_argument("--model")
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.data, a.root)
    elif a.action == "run":
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        run(a.root, a.kind, a.model)
    else:
        assess(a.root)
