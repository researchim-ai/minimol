"""One bounded supervised fungal binary-CDS screen, selected on development only."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_warmup_model import GeneWarmup


def rc(codes, labels):
    return np.array([3, 2, 1, 0, 4], np.uint8)[codes[::-1]].copy(), labels[::-1, ::-1].copy()


def loss_fn(logits, y, mask):
    mask = mask[:, None, :].expand_as(y)
    n = mask.sum().clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none") * mask).sum() / n
    prob = logits.float().sigmoid()
    dice = 1 - (2 * (prob * y * mask).sum() + 1) / ((prob * mask).sum() + (y * mask).sum() + 1)
    return bce + 0.25 * dice


def batch(codes, labels, indices, offsets, augment=None):
    xs, ys = [], []
    for i, offset in zip(indices, offsets, strict=True):
        x = np.array(codes[i, offset : offset + 16384])
        y = np.array(labels[i, :, offset : offset + 16384])
        if augment is not None and augment.random() < 0.5:
            x, y = rc(x, y)
        xs.append(x)
        ys.append(y)
    x = torch.as_tensor(np.stack(xs), device="cuda", dtype=torch.long)
    y = torch.as_tensor(np.stack(ys), device="cuda", dtype=torch.float32)
    mask = x < 4
    mask[:, :256] = False
    mask[:, -256:] = False
    return x, y, mask


def metrics(predictions, labels, codes, offsets):
    counts = np.zeros((2, 4), np.int64)
    brier = np.zeros(2, np.float64)
    n = 0
    for i, offset in enumerate(offsets):
        y = labels[i, :, offset : offset + 16384].astype(bool)
        p = predictions[i]
        mask = np.array(codes[i, offset : offset + 16384] < 4)
        mask[:256] = False
        mask[-256:] = False
        n += int(mask.sum())
        for strand in range(2):
            a, b = y[strand, mask], p[strand, mask] >= 0.5
            counts[strand] += [
                int((a & b).sum()),
                int((~a & b).sum()),
                int((a & ~b).sum()),
                int((~a & ~b).sum()),
            ]
            brier[strand] += np.square(p[strand, mask].astype(np.float64) - a).sum()
    if not n:
        raise ValueError("known bases required")
    tp, fp, fn, _ = counts.T
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(2, float), where=(2 * tp + fp + fn) > 0)
    return dict(
        macro_f1=float(f1.mean()),
        macro_brier=float((brier / n).mean()),
        strand_f1=f1.tolist(),
        strand_brier=(brier / n).tolist(),
        known_bases_per_strand=n,
        counts=counts.tolist(),
    )


def predict(model, codes, labels, offsets):
    model.eval()
    values = []
    with torch.inference_mode():
        for i in range(0, len(offsets), 2):
            ix = list(range(i, min(i + 2, len(offsets))))
            x, _, _ = batch(codes, labels, ix, [offsets[j] for j in ix])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x).float().sigmoid()
            values.append(p.cpu().numpy())
    return np.concatenate(values)


def profile(model, codes, labels, size):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x, y, mask = batch(codes, labels, list(range(size)), [0] * size)
    times = []
    model.train()
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tick = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(x), y, mask)
        loss.backward()
        torch.cuda.synchronize()
        times.append(time.monotonic() - tick)
    model.zero_grad(set_to_none=True)
    return dict(
        batch_size=size,
        step_seconds=times[-1],
        samples_per_second=size / times[-1],
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def train(config, out):
    config = Path(config)
    p = json.loads(config.read_text())
    for name, digest in p["code_sha256"].items():
        if sha(name) != digest:
            raise ValueError("frozen source changed")
    data = Path(p["data"])
    r = json.loads((data / "report.json").read_text())
    if sha(data / "report.json") != p["data_report_sha256"]:
        raise ValueError("data identity changed")
    for name, digest in r["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared data changed")
    if not torch.cuda.is_available():
        raise ValueError("host-capable GPU0 execution required")
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise ValueError("GPU admission requires12GiB free")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(p["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    codes = np.load(data / "train_codes.npy", mmap_mode="r")
    labels = np.load(data / "train_labels.npy", mmap_mode="r")
    vc = np.load(data / "validation_codes.npy", mmap_mode="r")
    vl = np.load(data / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((data / "validation_offsets.json").read_text())
    model = GeneWarmup().cuda()
    parameters = sum(x.numel() for x in model.parameters())
    if parameters > p["parameter_cap"]:
        raise ValueError("parameter cap")
    write(
        out / "started.json",
        dict(
            parameters=parameters,
            started_unix=time.time(),
            wall_cap_seconds=p["wall_cap_seconds"],
            device=torch.cuda.get_device_name(),
            config_sha256=sha(config),
        ),
    )
    profiles = []
    try:
        for size in p["profile_batches"]:
            if time.monotonic() - start > 120:
                break
            try:
                result = profile(model, codes, labels, size)
                result["admitted"] = result["peak_bytes"] < 0.8 * free
                profiles.append(result)
            except torch.cuda.OutOfMemoryError:
                profiles.append(dict(batch_size=size, admitted=False, error="CUDA_OOM"))
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                break
        write(out / "profiles.json", profiles)
        admitted = [x for x in profiles if x["admitted"]]
        if not admitted:
            raise ValueError("no admitted batch")
        size = max(admitted, key=lambda x: x["samples_per_second"])["batch_size"]
        del model
        torch.cuda.empty_cache()
        torch.manual_seed(p["seed"])
        model = GeneWarmup().cuda()
        with torch.no_grad():
            model.head.bias.copy_(
                torch.logit(torch.tensor(r["train_prior"], device="cuda").clamp(0.01, 0.99))
            )
        opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=0.01)
        history = []
        best = (-1.0, -float("inf"))
        best_epoch = None
        steps = 0
        steps_epoch = math.ceil(len(codes) / size)
        total_steps = p["epochs"] * steps_epoch
        constant = np.broadcast_to(
            np.array(r["train_prior"], np.float32)[None, :, None], (len(offsets), 2, 16384)
        )
        write(out / "constant.json", metrics(constant, vl, vc, offsets))
        for epoch in range(1, p["epochs"] + 1):
            rng = np.random.default_rng(p["seed"] + epoch)
            indices = rng.permutation(len(codes))
            losses = []
            model.train()
            tick = time.monotonic()
            for i in range(0, len(indices), size):
                if time.monotonic() - start > p["wall_cap_seconds"] - 30:
                    break
                ix = indices[i : i + size]
                patch_offsets = rng.integers(0, 81921, len(ix)).tolist()
                x, y, mask = batch(codes, labels, ix, patch_offsets, rng)
                lr = (
                    p["lr"]
                    * (0.1 + 0.9 * (1 + math.cos(math.pi * steps / total_steps)) / 2)
                    * min(1, (steps + 1) / steps_epoch)
                )
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(model(x), y, mask)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
                steps += 1
            if not losses:
                break
            probabilities = predict(model, vc, vl, offsets)
            score = metrics(probabilities, vl, vc, offsets)
            h = dict(
                epoch=epoch,
                steps=steps,
                train_loss=float(np.mean(losses)),
                validation=score,
                epoch_seconds=time.monotonic() - tick,
                elapsed_seconds=time.monotonic() - start,
            )
            history.append(h)
            key = (score["macro_f1"], -score["macro_brier"])
            if key > best:
                best, best_epoch = key, epoch
                torch.save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best.pt"
                )
                np.savez_compressed(out / "validation_predictions.npz", probabilities=probabilities)
            (out / "progress.json").write_text(json.dumps(h, indent=2) + "\n")
            print(json.dumps(h), flush=True)
            if time.monotonic() - start > p["wall_cap_seconds"] - 30:
                break
        if best_epoch is None:
            raise ValueError("no validated checkpoint within budget")
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        replay = predict(model, vc, vl, offsets)
        saved = np.load(out / "validation_predictions.npz", allow_pickle=False)["probabilities"]
        error = float(np.max(np.abs(replay - saved)))
        if error > 1e-6:
            raise ValueError("checkpoint prediction replay mismatch")
        report = dict(
            status="COMPLETE_BOUNDED_BINARY_CDS_DEVELOPMENT",
            parameters=parameters,
            batch_size=size,
            epochs_completed=len(history),
            best_epoch=best_epoch,
            history=history,
            validation=metrics(replay, vl, vc, offsets),
            seconds=time.monotonic() - start,
            device=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
            model_sha256=sha(out / "best.pt"),
            config_sha256=sha(config),
            data_report_sha256=p["data_report_sha256"],
            checkpoint_replay_max_abs_error=error,
            training_stage="binary CDS warmup only; not structured gene model",
            independent_test=False,
            carbon_a_training_exposure="both development sources were publisher training data for Carbon-A",
            criterion="max validation macroF1 at0.5; tie lowerBrier; earlier epoch",
            new_gene_decoder=False,
        )
        write(out / "report.json", report)
        shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    except Exception as e:
        write(
            out / "failure.json",
            dict(
                error_type=type(e).__name__, error=str(e), elapsed_seconds=time.monotonic() - start
            ),
        )
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    train(a.config, a.out)
