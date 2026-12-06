"""Explicit GPU0 wrapper for the frozen measured-task SFT backend."""

import argparse
import json
import time

from minimol import research_sft as sft
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_data import read_lines, write_lines
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def admit(path, device, *, is_config=False):
    if device not in ["cpu", "cuda:0"]:
        raise ValueError("CPU or explicitly selected GPU0 required")
    path = workspace_path(path, "configs" if is_config else "artifacts")
    cfg = read_json(path if is_config else path / "config.json")
    if cfg["device"] != device:
        raise ValueError("explicit device must match saved SFT configuration")
    if device == "cuda:0":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("GPU0 unavailable")
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.35, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
    return path


def turn_end_ids(tokenizer):
    """Use the reviewed native Qwen chat boundary,not a JSON substring heuristic."""
    token = "<|im_end|>"
    vocabulary = tokenizer.get_vocab()
    if token not in vocabulary or token not in tokenizer.chat_template:
        raise ValueError("reviewed native Qwen assistant boundary required")
    turn = vocabulary[token]
    probe = tokenizer.apply_chat_template(
        [dict(role="user", content="probe"), dict(role="assistant", content='{"prediction":0.0}')],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if (
        turn not in probe
        or tokenizer.decode(probe[len(probe) - 1 - probe[::-1].index(turn) + 1 :]).strip()
    ):
        raise ValueError("native assistant end must terminate the template before whitespace only")
    return sorted(set([tokenizer.eos_token_id, turn]))


def generate(run, out, *, variant="adapter", max_rows=128, max_new_tokens=32, seconds=180):
    import torch

    if (
        variant not in ["base", "adapter"]
        or type(max_rows) is not int
        or not 1 <= max_rows <= 128
        or type(max_new_tokens) is not int
        or not 1 <= max_new_tokens <= 128
        or not 0 < seconds <= 180
    ):
        raise ValueError("bounded native-turn generation required")
    torch.set_num_threads(2)
    run = workspace_path(run, "artifacts")
    model, tokenizer, config, report = sft.runtime(run)
    stop = turn_end_ids(tokenizer)
    root, manifest, _, _, _ = sft.metadata(config.export)
    if (
        manifest["identity"] != report["export_identity"]
        or sha256_file(root / "validation_prompts.jsonl")
        != manifest["files"]["validation_prompts.jsonl"]
    ):
        raise ValueError("public prompt/export identity changed")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    started = time.monotonic()
    predictions = []
    for row in read_lines(root / "validation_prompts.jsonl"):
        if len(predictions) >= max_rows or time.monotonic() - started >= seconds:
            break
        if row["split"] != "validation" or [m["role"] for m in row["messages"]] != [
            "system",
            "user",
        ]:
            raise ValueError("public validation prompts only")
        ids = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        context = getattr(model.config, "max_position_embeddings", config.max_length)
        if len(ids) + max_new_tokens > min(context, config.max_length):
            raise ValueError("context budget exceeded;no truncation")
        batch = torch.tensor([ids], device=config.device)
        kwargs = dict(
            input_ids=batch,
            attention_mask=torch.ones_like(batch),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop,
        )
        if variant == "base":
            with model.disable_adapter(), torch.inference_mode():
                tokens = model.generate(**kwargs)
        else:
            with torch.inference_mode():
                tokens = model.generate(**kwargs)
        predictions.append(
            dict(
                id=row["id"],
                response=tokenizer.decode(tokens[0, len(ids) :], skip_special_tokens=True),
            )
        )
    write_lines(out / "predictions.jsonl", predictions)
    r = dict(
        schema="minimol_sft_native_turn_generation_v2",
        variant=variant,
        rows=len(predictions),
        requested_rows=max_rows,
        complete_validation=len(predictions) == manifest["splits"]["validation"]["rows"],
        run=str(run),
        run_report_sha256=sha256_file(run / "report.json"),
        export_identity=manifest["identity"],
        eos_token_ids=stop,
        max_new_tokens=max_new_tokens,
        generation_seconds=time.monotonic() - started,
        prediction_sha256=sha256_file(out / "predictions.jsonl"),
        gold_targets_read=False,
        test_labels_read=False,
        code_sha256=sha256_file(__file__),
        sft_runtime_sha256=sha256_file(sft.__file__),
        retries=0,
        json_extraction_or_repair=False,
        scope="Native assistant-turn termination correction;previous development cohort,not independent confirmation;no weight changes",
    )
    write_json(out / "report.json", r)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("train")
    q.add_argument("config")
    q.add_argument("--out", required=True)
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q = sub.add_parser("verify")
    q.add_argument("run")
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q = sub.add_parser("generate")
    q.add_argument("run")
    q.add_argument("--out", required=True)
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q.add_argument("--variant", choices=["base", "adapter"], default="adapter")
    q.add_argument("--max-rows", type=int, default=128)
    q.add_argument("--max-new-tokens", type=int, default=32)
    q.add_argument("--seconds", type=int, default=180)
    a = p.parse_args(argv)
    if a.command == "train":
        path = admit(a.config, a.device, is_config=True)
        r = sft.train(path, a.out)
    elif a.command == "verify":
        path = admit(a.run, a.device)
        r = sft.verify(path)
    else:
        path = admit(a.run, a.device)
        r = generate(
            path,
            a.out,
            variant=a.variant,
            max_rows=a.max_rows,
            max_new_tokens=a.max_new_tokens,
            seconds=a.seconds,
        )
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
