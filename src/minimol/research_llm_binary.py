"""Secondary binary response-likelihood diagnostic;not repaired free generation."""

import argparse
import json
import time

import numpy as np
import torch

from minimol import research_llm_pilot as pilot
from minimol import research_sft as sft
from minimol.hub.core import cache_destination, write_json
from minimol.research_data import read_lines, write_lines
from minimol.tracking import sha256_file


def candidates(tokenizer, messages, max_length):
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    results = []
    for value in [0.0, 1.0]:
        full = tokenizer.apply_chat_template(
            messages + [dict(role="assistant", content=json.dumps(dict(prediction=value)))],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        if full[: len(prefix)] != prefix or len(full) <= len(prefix) or len(full) > max_length:
            raise ValueError("full native binary completion context required;no truncation")
        results.append((full, len(prefix)))
    return results


def loglikelihood(model, ids, start, device):
    x = torch.tensor([ids], device=device)
    with torch.inference_mode():
        logits = (
            model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, start - 1 : -1].float()
        )
        labels = x[0, start:]
        return float(logits.log_softmax(-1).gather(1, labels[:, None]).sum())


def classify(run, out, *, device="cpu", variant="adapter", max_rows=128, seconds=120):
    if (
        variant not in ["base", "adapter"]
        or type(max_rows) is not int
        or not 1 <= max_rows <= 128
        or not 0 < seconds <= 120
    ):
        raise ValueError("bounded two-response diagnostic required")
    run = pilot.admit(run, device)
    torch.set_num_threads(2)
    model, tokenizer, cfg, report = sft.runtime(run)
    root, manifest, _, dataset, _ = sft.metadata(cfg.export)
    if (
        dataset.target_kind != "binary"
        or manifest["identity"] != report["export_identity"]
        or sha256_file(root / "validation_prompts.jsonl")
        != manifest["files"]["validation_prompts.jsonl"]
    ):
        raise ValueError("pinned binary public prompts required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    rows = []
    started = time.monotonic()
    for row in read_lines(root / "validation_prompts.jsonl"):
        if len(rows) >= max_rows or time.monotonic() - started >= seconds:
            break
        if row["split"] != "validation" or [m["role"] for m in row["messages"]] != [
            "system",
            "user",
        ]:
            raise ValueError("public prompts only")
        answers = candidates(tokenizer, row["messages"], cfg.max_length)
        if variant == "base":
            with model.disable_adapter():
                scores = [loglikelihood(model, ids, start, cfg.device) for ids, start in answers]
        else:
            scores = [loglikelihood(model, ids, start, cfg.device) for ids, start in answers]
        p = float(np.exp(scores[1] - np.logaddexp(*scores)))
        rows.append(dict(id=row["id"], prediction=p))
    write_lines(out / "predictions.jsonl", rows)
    r = dict(
        schema="minimol_llm_binary_likelihood_v1",
        rows=len(rows),
        variant=variant,
        complete_validation=len(rows) == manifest["splits"]["validation"]["rows"],
        interpretation="P(answer1 | either full native JSON answer0 or answer1),uncalibrated response-set likelihood;not free generation or P(biological outcome)",
        summed_completion_loglikelihood=True,
        includes_native_assistant_end=True,
        private_targets_read=False,
        test_labels_read=False,
        independent_assessment=False,
        primary_free_generation_failure_preserved=True,
        generation_seconds=time.monotonic() - started,
        run_report_sha256=sha256_file(run / "report.json"),
        code_sha256=sha256_file(__file__),
        sft_runtime_sha256=sha256_file(sft.__file__),
        admission_runtime_sha256=sha256_file(pilot.__file__),
        prediction_sha256=sha256_file(out / "predictions.jsonl"),
        publication=False,
    )
    write_json(out / "report.json", r)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--variant", choices=["base", "adapter"], default="adapter")
    p.add_argument("--max-rows", type=int, default=128)
    p.add_argument("--seconds", type=int, default=120)
    a = p.parse_args(argv)
    r = classify(
        a.run, a.out, device=a.device, variant=a.variant, max_rows=a.max_rows, seconds=a.seconds
    )
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
