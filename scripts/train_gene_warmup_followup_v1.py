"""Bounded convergence follow-up of the same model; fresh optimizer, no architecture search."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from train_gene_warmup_v1 import batch, loss_fn, metrics, predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_warmup_model import GeneWarmup


def run(config, out):
    p = json.loads(Path(config).read_text())
    parent = Path(p["parent"])
    prior = json.loads((parent / "report.json").read_text())
    if (
        sha(parent / "report.json") != p["parent_report_sha256"]
        or sha(parent / "best.pt") != prior["model_sha256"]
    ):
        raise ValueError("initial validated checkpoint changed")
    for path, digest in p["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("followup source changed")
    data = Path(p["data"])
    dr = json.loads((data / "report.json").read_text())
    if sha(data / "report.json") != prior["data_report_sha256"]:
        raise ValueError("data identity changed")
    for name, digest in dr["files"].items():
        if sha(data / name) != digest:
            raise ValueError("prepared data changed")
    if not torch.cuda.is_available():
        raise ValueError("host GPU required")
    if torch.cuda.mem_get_info()[0] < p["minimum_free_bytes"]:
        raise ValueError("known batch memory admission failed")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(11)
    torch.backends.cuda.matmul.allow_tf32 = True
    write(
        out / "started.json",
        dict(
            started_unix=time.time(),
            inherited_seconds=prior["seconds"],
            wall_cap_total=1200,
            batch_size=64,
        ),
    )
    tc = np.load(data / "train_codes.npy", mmap_mode="r")
    ty = np.load(data / "train_labels.npy", mmap_mode="r")
    vc = np.load(data / "validation_codes.npy", mmap_mode="r")
    vy = np.load(data / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((data / "validation_offsets.json").read_text())
    model = GeneWarmup().cuda()
    model.load_state_dict(torch.load(parent / "best.pt", map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=0.01)
    best = (prior["validation"]["macro_f1"], -prior["validation"]["macro_brier"])
    best_epoch = 0
    history = []
    steps = 0
    shutil.copyfile(parent / "best.pt", out / "best.pt")
    shutil.copyfile(parent / "validation_predictions.npz", out / "validation_predictions.npz")
    size = 64
    steps_epoch = math.ceil(len(tc) / size)
    total = p["epochs"] * steps_epoch
    try:
        for epoch in range(1, p["epochs"] + 1):
            rng = np.random.default_rng(111 + epoch)
            indices = rng.permutation(len(tc))
            losses = []
            model.train()
            for i in range(0, len(indices), size):
                if time.monotonic() - tick > p["additional_wall_cap_seconds"] - 30:
                    break
                ix = indices[i : i + size]
                off = rng.integers(0, 81921, len(ix)).tolist()
                x, y, mask = batch(tc, ty, ix, off, rng)
                for group in optimizer.param_groups:
                    group["lr"] = p["lr"] * (
                        0.1 + 0.9 * (1 + math.cos(math.pi * steps / total)) / 2
                    )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(model(x), y, mask)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                steps += 1
                losses.append(float(loss.detach()))
            if not losses:
                break
            h = dict(
                epoch=epoch,
                steps=steps,
                train_loss=float(np.mean(losses)),
                elapsed_seconds=time.monotonic() - tick,
            )
            if (
                epoch % 5 == 0
                or epoch == p["epochs"]
                or time.monotonic() - tick > p["additional_wall_cap_seconds"] - 30
            ):
                value = predict(model, vc, vy, offsets)
                score = metrics(value, vy, vc, offsets)
                h["validation"] = score
                key = (score["macro_f1"], -score["macro_brier"])
                if key > best:
                    best, best_epoch = key, epoch
                    torch.save(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        out / "best.pt",
                    )
                    np.savez_compressed(out / "validation_predictions.npz", probabilities=value)
            history.append(h)
            (out / "progress.json").write_text(json.dumps(h, indent=2) + "\n")
            if "validation" in h:
                print(json.dumps(h), flush=True)
            if time.monotonic() - tick > p["additional_wall_cap_seconds"] - 30:
                break
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        value = predict(model, vc, vy, offsets)
        old = np.load(out / "validation_predictions.npz", allow_pickle=False)["probabilities"]
        error = float(np.max(np.abs(value - old)))
        if error > 1e-6:
            raise ValueError("checkpoint replay mismatch")
        write(
            out / "report.json",
            dict(
                status="COMPLETE_SAME_ARCHITECTURE_CONVERGENCE_DEVELOPMENT",
                parameters=3497170,
                parent_report_sha256=p["parent_report_sha256"],
                optimizer="freshAdamW; this is fine-tuning,not exact optimizer resume",
                best_followup_epoch=best_epoch,
                epochs_completed=len(history),
                history=history,
                validation=metrics(value, vy, vc, offsets),
                seconds=time.monotonic() - tick,
                series_seconds=prior["seconds"] + time.monotonic() - tick,
                batch_size=64,
                model_sha256=sha(out / "best.pt"),
                checkpoint_replay_max_abs_error=error,
                config_sha256=sha(config),
                independent_test=False,
                full_gene_model=False,
                architecture_changed=False,
            ),
        )
        shutil.copyfile("LICENSE-WEIGHTS", out / "LICENSE-WEIGHTS")
    except Exception as e:
        write(
            out / "failure.json",
            dict(
                error_type=type(e).__name__, error=str(e), elapsed_seconds=time.monotonic() - tick
            ),
        )
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.config, a.out)
