"""Bounded continuation on broader TRAIN, preserving all reserved data boundaries."""

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from train_gene_warmup_v1 import loss_fn, metrics, predict, rc

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext
from minimol.gene_warmup_model import GeneWarmup


def progress(path, value):
    temporary = path.with_suffix(".tmp")
    write(temporary, value)
    temporary.replace(path)


def crop_arrays(codes, labels, indices, offsets, length, rng=None):
    xs, ys = [], []
    for i, offset in zip(indices, offsets, strict=True):
        if length not in (16384, 32768) or not 0 <= offset <= 98304 - length:
            raise ValueError("unsupported crop coordinates")
        x = np.array(codes[i, offset : offset + length])
        y = np.array(labels[i, :, offset : offset + length])
        if rng is not None and rng.random() < 0.5:
            x, y = rc(x, y)
        xs.append(x)
        ys.append(y)
    return np.stack(xs), np.stack(ys)


def cuda_batch(codes, labels, indices, offsets, length, rng):
    xs, ys = crop_arrays(codes, labels, indices, offsets, length, rng)
    x = torch.as_tensor(xs, device="cuda", dtype=torch.long)
    y = torch.as_tensor(ys, device="cuda", dtype=torch.float32)
    mask = x < 4
    mask[:, :256] = False
    mask[:, -256:] = False
    return x, y, mask


def predict_32k(model, codes, offsets):
    """Score the exact same 16kb cores, with extra input flanks where available."""
    model.eval()
    values = []
    with torch.inference_mode():
        for i, offset in enumerate(offsets):
            start = max(0, min(65536, offset - 8192))
            x = torch.tensor(
                np.array(codes[i : i + 1, start : start + 32768]), device="cuda", dtype=torch.long
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value = model(x).float().sigmoid()
            values.append(value[0, :, offset - start : offset - start + 16384].cpu().numpy())
    return np.stack(values)


def run(config, out):
    p = json.loads(Path(config).read_text())
    for name, digest in p["code_sha256"].items():
        if sha(name) != digest:
            raise ValueError("frozen code changed")
    data = Path(p["data"])
    report = json.loads((data / "report.json").read_text())
    if sha(data / "report.json") != p["data_report_sha256"]:
        raise ValueError("data report changed")
    validation = Path(report["validation_data"])
    if sha(validation / "report.json") != report["validation_report_sha256"]:
        raise ValueError("validation report changed")
    vr = json.loads((validation / "report.json").read_text())
    for root, receipt in [(data, report), (validation, vr)]:
        for name, digest in receipt["files"].items():
            if sha(root / name) != digest:
                raise ValueError("prepared arrays changed")
    parent = Path(p["parent"])
    if sha(parent / "best.pt") != p["parent_checkpoint_sha256"]:
        raise ValueError("parent checkpoint changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < p["minimum_free_bytes"]:
        raise ValueError("GPU admission failed before training")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(p["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    tick = time.monotonic()
    write(
        out / "started.json",
        dict(
            config_sha256=sha(config),
            started_unix=time.time(),
            device=torch.cuda.get_device_name(),
            wall_cap_seconds=p["wall_cap_seconds"],
        ),
    )
    try:
        tc = np.load(data / "train_codes.npy", mmap_mode="r")
        ty = np.load(data / "train_labels.npy", mmap_mode="r")
        vc = np.load(validation / "validation_codes.npy", mmap_mode="r")
        vy = np.load(validation / "validation_labels.npy", mmap_mode="r")
        offsets = json.loads((validation / "validation_offsets.json").read_text())
        state = torch.load(parent / "best.pt", map_location="cpu", weights_only=True)
        model = (GeneContext() if p["variant"] == "recurrent" else GeneWarmup()).cuda()
        model.load_state_dict(state)
        if sum(x.numel() for x in model.parameters()) > 5000000:
            raise ValueError("5M parameter cap")
        parent_pred = predict(model, vc, vy, offsets)
        old_pred = np.load(parent / "validation_predictions.npz")["probabilities"]
        parent_error = float(np.abs(parent_pred - old_pred).max())
        if parent_error > 1e-6:
            raise ValueError("parent replay mismatch")
        parent_score = metrics(parent_pred, vy, vc, offsets)
        long_parent = predict_32k(model, vc, offsets)
        np.savez_compressed(out / "parent_32k_predictions.npz", probabilities=long_parent)
        best = (parent_score["macro_f1"], -parent_score["macro_brier"])
        best_step = 0
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best.pt")
        np.savez_compressed(out / "validation_predictions.npz", probabilities=parent_pred)
        groups = (
            model.parameter_groups(p["lr"], p["branch_lr"])
            if p["variant"] == "recurrent"
            else [dict(params=list(model.parameters()), lr=p["lr"], initial_lr=p["lr"])]
        )
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        torch.manual_seed(p["seed"])
        metadata = json.loads((data / "train_rows.json").read_text())
        by_genus = {}
        for i, row in enumerate(metadata):
            by_genus.setdefault(row["taxaonomy"][-1], []).append(i)
        ti = []
        for genus in sorted(by_genus):
            ti.extend(
                sorted(
                    by_genus[genus],
                    key=lambda i: hashlib.sha256(
                        json.dumps(metadata[i], sort_keys=True).encode()
                    ).digest(),
                )[:10]
            )
        write(
            out / "diagnostic_selection.json",
            dict(
                indices=ti,
                genus_counts={g: min(10, len(ix)) for g, ix in by_genus.items()},
                selection="metadata SHA256 before diagnostic targets, already trained-on crops, not holdout",
            ),
        )
        diagnostic_codes, diagnostic_labels = np.array(tc[ti]), np.array(ty[ti])
        diagnostic_offsets = [32768] * len(ti)
        diagnostic_parent = metrics(
            predict(model, diagnostic_codes, diagnostic_labels, diagnostic_offsets),
            diagnostic_labels,
            diagnostic_codes,
            diagnostic_offsets,
        )
        rng = np.random.default_rng(p["seed"])
        history, losses, steps = [], [], 0
        length_steps = {16384: 0, 32768: 0}
        seen = set()
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, p["max_steps"] + 1):
            if time.monotonic() - tick > p["wall_cap_seconds"] - 30:
                break
            length = 16384 if step % 2 else 32768
            size = p["batch_by_length"][str(length)]
            indices = rng.choice(len(tc), size, replace=False)
            seen.update(map(int, indices))
            off = rng.integers(0, 98304 - length + 1, size).tolist()
            x, y, mask = cuda_batch(tc, ty, indices, off, length, rng)
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * (
                    0.1 + 0.9 * (1 + math.cos(math.pi * (step - 1) / p["max_steps"])) / 2
                )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x), y, mask)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            steps = step
            length_steps[length] += 1
            losses.append(float(loss.detach()))
            if (
                step % p["eval_every"] == 0
                or step == p["max_steps"]
                or time.monotonic() - tick > p["wall_cap_seconds"] - 30
            ):
                pred = predict(model, vc, vy, offsets)
                score = metrics(pred, vy, vc, offsets)
                h = dict(
                    step=step,
                    validation=score,
                    loss=float(np.mean(losses)),
                    seconds=time.monotonic() - tick,
                )
                history.append(h)
                losses = []
                if (score["macro_f1"], -score["macro_brier"]) > best:
                    best = (score["macro_f1"], -score["macro_brier"])
                    best_step = step
                    torch.save(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        out / "best.pt",
                    )
                    np.savez_compressed(out / "validation_predictions.npz", probabilities=pred)
                progress(out / "progress.json", h)
                print(json.dumps(h), flush=True)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        replay = predict(model, vc, vy, offsets)
        saved = np.load(out / "validation_predictions.npz")["probabilities"]
        error = float(np.abs(replay - saved).max())
        if error > 1e-6:
            raise ValueError("checkpoint replay mismatch")
        diagnostic_selected = metrics(
            predict(model, diagnostic_codes, diagnostic_labels, diagnostic_offsets),
            diagnostic_labels,
            diagnostic_codes,
            diagnostic_offsets,
        )
        long_final = predict_32k(model, vc, offsets)
        np.savez_compressed(out / "validation_32k_predictions.npz", probabilities=long_final)
        write(
            out / "report.json",
            dict(
                status="COMPLETE_EXPANDED_TRAIN_GENE_CONTEXT_DEVELOPMENT",
                variant=p["variant"],
                train_diagnostic_parent=diagnostic_parent,
                train_diagnostic_selected=diagnostic_selected,
                train_diagnostic="up to10 fixed metadata-selected TRAIN crops per genus; not holdout or directly comparable to previous3genus diagnostic",
                config_sha256=sha(config),
                data_report_sha256=p["data_report_sha256"],
                parent_checkpoint_sha256=p["parent_checkpoint_sha256"],
                model_sha256=sha(out / "best.pt"),
                parameters=sum(x.numel() for x in model.parameters()),
                steps_completed=steps,
                length_steps=length_steps,
                distinct_train_rows_seen=len(seen),
                best_step=best_step,
                parent_validation=parent_score,
                validation=metrics(replay, vy, vc, offsets),
                parent_32k=metrics(long_parent, vy, vc, offsets),
                validation_32k=metrics(long_final, vy, vc, offsets),
                history=history,
                seconds=time.monotonic() - tick,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                checkpoint_replay_max_abs_error=error,
                parent_replay_max_abs_error=parent_error,
                optimizer="fresh AdamW; continuation, not exact resume",
                independent_test=False,
                interventions="broader TRAIN plus additional optimization jointly changed; not a causal data ablation",
                full_gene_model=False,
                source_is_carbon_a_training_corpus=True,
            ),
        )
        shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    except Exception as error:
        write(
            out / "failure.json",
            dict(
                error_type=type(error).__name__, error=str(error), seconds=time.monotonic() - tick
            ),
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.config, args.out)
