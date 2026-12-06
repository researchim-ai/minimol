"""Fixed-feature residual fitting: no gradient or normalization drift in either trunk."""

import copy
import math
import time

import torch
from torch.nn import functional as F

from minimol.training.reg_activity_corrector import score


def fit_head(head, train, val, config, deadline):
    device = next(head.parameters()).device
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["head_lr"], weight_decay=0.01)
    generator = torch.Generator().manual_seed(config["seed"])
    head.eval()
    with torch.no_grad():
        initial = score((val["base_mu"] + head(val["features"])).cpu(), val["y"].cpu())
    best = copy.deepcopy(head.state_dict())
    best_metric, best_epoch = initial, 0
    history = []
    steps = 0
    batches = math.ceil(len(train["y"]) / config["head_batch_size"])
    for epoch in range(config["head_epochs"]):
        if time.monotonic() > deadline - 35:
            break
        head.train()
        order = torch.randperm(len(train["y"]), generator=generator).to(device)
        for ids in order.split(config["head_batch_size"]):
            if time.monotonic() > deadline - 35:
                head.load_state_dict(best)
                return {
                    "status": "INCOMPLETE",
                    "initial": initial,
                    "best": best_metric,
                    "epochs": len(history),
                    "steps": steps,
                    "history": history,
                    "best_epoch": best_epoch,
                }
            progress = steps / max(1, batches * config["head_epochs"] - 1)
            optimizer.param_groups[0]["lr"] = (
                config["head_lr"] * 0.5 * (1 + math.cos(math.pi * progress))
            )
            optimizer.zero_grad(set_to_none=True)
            mu = train["base_mu"][ids] + head(train["features"][ids])
            loss = F.mse_loss(mu, train["teacher_mu"][ids]) + 0.1 * F.smooth_l1_loss(
                mu, train["y"][ids], beta=0.5
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite prefix fit")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        head.eval()
        with torch.no_grad():
            mu = val["base_mu"] + head(val["features"])
            metric = score(mu.cpu(), val["y"].cpu())
            teacher_mse = float(F.mse_loss(mu, val["teacher_mu"]))
            probe_ids = train.get(
                "probe_ids", torch.arange(min(8192, len(train["y"])), device=device)
            )
            probe_mu = train["base_mu"][probe_ids] + head(train["features"][probe_ids])
            train_teacher_mse = float(F.mse_loss(probe_mu, train["teacher_mu"][probe_ids]))
        if metric["mae"] < best_metric["mae"]:
            best_metric, best_epoch, best = metric, epoch + 1, copy.deepcopy(head.state_dict())
        history.append(
            {
                "epoch": epoch + 1,
                "steps": steps,
                "validation": metric,
                "validation_teacher_mse": teacher_mse,
                "train_probe_teacher_mse": train_teacher_mse,
            }
        )
        print(history[-1], flush=True)
    head.load_state_dict(best)
    return {
        "status": "COMPLETED" if len(history) == config["head_epochs"] else "INCOMPLETE",
        "initial": initial,
        "best": best_metric,
        "epochs": len(history),
        "steps": steps,
        "history": history,
        "best_epoch": best_epoch,
    }
