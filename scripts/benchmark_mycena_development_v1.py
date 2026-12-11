"""Frozen Mycena transfer evaluation, native Carbon-A and two compact checkpoints."""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from assess_gene_context_v3 import checked_metrics, restored_rc
from train_gene_context_v3 import predict_32k
from train_gene_warmup_v1 import predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext
from minimol.gene_warmup_model import GeneWarmup


def run(root):
    root = Path(root)
    protocol = json.loads((root / "protocol.json").read_text())
    data = root / "data"
    report = json.loads((data / "report.json").read_text())
    if report["protocol_sha256"] != sha(root / "protocol.json") or protocol[
        "selection_sha256"
    ] != sha(root / "selection.json"):
        raise ValueError("frozen input protocol changed")
    for path, digest in protocol["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("frozen source changed")
    for name, digest in report["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared arrays changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise ValueError("10GiB free host GPU required")
    out = root / "benchmark"
    out.mkdir(exist_ok=False)
    tick = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(71)
    torch.backends.cuda.matmul.allow_tf32 = True

    def timeout(*_):
        raise TimeoutError("frozen360second assessment budget exhausted")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(protocol["maximum_worker_seconds"])
    write(
        out / "started.json",
        dict(
            started_unix=time.time(),
            device=torch.cuda.get_device_name(),
            protocol_sha256=sha(root / "protocol.json"),
            wall_cap_seconds=protocol["maximum_worker_seconds"],
        ),
    )
    try:
        codes = np.load(data / "validation_codes.npy", mmap_mode="r")
        labels = np.load(data / "validation_labels.npy", mmap_mode="r")
        offsets = json.loads((data / "validation_offsets.json").read_text())
        selection = json.loads((root / "selection.json").read_text())
        prefixes = [x["prefix"] for x in selection["chosen"]]
        results, details = {}, {}

        def persist(name, values, parameters, context, passes, extra=None):
            if values.shape != (len(offsets), 2, 16384) or not np.isfinite(values).all():
                raise ValueError("invalid aligned predictions")
            path = out / (name + ".npz")
            np.savez_compressed(path, probabilities=values)
            results[name] = dict(
                scores=checked_metrics(values, labels, codes, offsets),
                parameters=parameters,
                context_bp=context,
                forward_passes=passes,
                predictions_sha256=sha(path),
                **(extra or {}),
            )
            grouped = {}
            for prefix in sorted(set(prefixes)):
                ix = [i for i, p in enumerate(prefixes) if p == prefix]
                known = sum(
                    int((codes[i, offsets[i] + 256 : offsets[i] + 16384 - 256] < 4).sum())
                    for i in ix
                )
                grouped[prefix] = (
                    checked_metrics(values[ix], labels[ix], codes[ix], [offsets[i] for i in ix])
                    if known
                    else dict(status="NOT_SCORABLE_ZERO_KNOWN_BASES", known_bases_per_strand=0)
                )
            details[name] = grouped
            write(
                out / f"progress-{name}.json", dict(completed=name, seconds=time.monotonic() - tick)
            )
            print(
                json.dumps(
                    dict(
                        completed=name,
                        scores=results[name]["scores"],
                        seconds=time.monotonic() - tick,
                    )
                ),
                flush=True,
            )

        prior_path = Path("artifacts/gene_multigenus_v2/data/report.json")
        if sha(prior_path) != protocol["train_prior_data_report_sha256"]:
            raise ValueError("frozen TRAIN prior changed")
        prior = json.loads(prior_path.read_text())["train_prior"]
        constant = np.broadcast_to(
            np.array(prior, np.float32)[None, :, None], (len(offsets), 2, 16384)
        )
        persist(
            "train_prior",
            constant,
            2,
            0,
            0,
            dict(prior_source="original3genus TRAIN only; fixed before Mycena labels"),
        )
        reverse = np.array([3, 2, 1, 0, 4], np.uint8)[codes[:, ::-1]].copy()
        reverse_y = labels[:, ::-1, ::-1].copy()
        reverse_offsets = [98304 - offset - 16384 for offset in offsets]
        for variant in ["control", "recurrent"]:
            receipt = protocol["checkpoints"][variant]
            if sha(receipt["path"]) != receipt["sha256"]:
                raise ValueError("frozen checkpoint changed")
            model = (GeneContext() if variant == "recurrent" else GeneWarmup()).cuda().eval()
            model.load_state_dict(
                torch.load(receipt["path"], map_location="cpu", weights_only=True)
            )
            for length in protocol["own_contexts"]:
                native = (
                    predict(model, codes, labels, offsets)
                    if length == 16384
                    else predict_32k(model, codes, offsets)
                )
                rc = (
                    predict(model, reverse, reverse_y, reverse_offsets)
                    if length == 16384
                    else predict_32k(model, reverse, reverse_offsets)
                )
                persist(f"{variant}_{length}_native", native, receipt["parameters"], length, 1)
                persist(
                    f"{variant}_{length}_rc_average",
                    (native + restored_rc(rc)) / 2,
                    receipt["parameters"],
                    length,
                    2,
                )
            del model
            torch.cuda.empty_cache()
        model_path = Path(protocol["carbon_path"])
        for name, digest in protocol["carbon_inventory"].items():
            if sha(model_path / name) != digest:
                raise ValueError("previously inventoried Carbon model/code changed")
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        model = (
            AutoModelForTokenClassification.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
        )
        carbon, oov = [], 0
        for i, offset in enumerate(offsets):
            text = "".join("ACGTN"[int(v)] for v in codes[i])
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
            if ids.shape != (1, 16384):
                raise ValueError("native sixmer token count changed")
            oov += int((ids < 32).sum())
            with torch.inference_mode():
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                if logits.shape != (1, 196608, 2):
                    raise ValueError("Carbon strand/base layout changed")
                value = (
                    logits.reshape(1, 2, 98304, 2)[:, :, offset : offset + 16384]
                    .float()
                    .softmax(-1)[0, :, :, 1]
                )
            carbon.append(value.cpu().numpy())
        persist(
            "carbon_a_98304_native",
            np.stack(carbon),
            sum(p.numel() for p in model.parameters()),
            98304,
            1,
            dict(unknown_sixmer_tokens=oov),
        )
        write(out / "by_prefix.json", details)
        write(
            out / "report.json",
            dict(
                status="COMPLETE_FROZEN_MYCENA_DEVELOPMENT_TRANSFER_EVALUATION",
                scores=results,
                seconds=time.monotonic() - tick,
                protocol_sha256=sha(root / "protocol.json"),
                data_report_sha256=sha(data / "report.json"),
                independent_sklearn_metric_replay=True,
                rows=len(offsets),
                source_prefixes=len(set(prefixes)),
                independent_genomes_known=False,
                scoring_cores_nonoverlapping=True,
                source_is_carbon_a_training_corpus=True,
                independent_test=False,
                fits=0,
                calibration=False,
                reserved_assessment_opened=False,
                scope="BinaryCDS development transfer, not full genes; new own-genus holdout, unmatched pretraining/context; no threshold or model changes",
            ),
        )
    except Exception as error:
        write(
            out / "failure.json",
            dict(
                error_type=type(error).__name__, error=str(error), seconds=time.monotonic() - tick
            ),
        )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="artifacts/mycena_development_v1")
    run(parser.parse_args().root)
