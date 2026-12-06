"""Frozen-DNA feature repair for only the newly allocated projection directions."""

import copy
import math
import time

import torch

from minimol.models.lowrank_growth import train_added_rank_only
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader


@torch.no_grad()
def extract(model, arrays, scaler, device, deadline):
    model.eval()
    n = len(arrays["y"])
    projection = model.construct.project[1]
    features = torch.empty(n, 2, projection.right.in_features, device=device)
    expanded = torch.empty(n, 3, device=device)
    actual = torch.empty(n, 3, device=device)
    captured, other = [], []
    h = projection.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    g = model.expanded.register_forward_hook(lambda module, args, output: other.append(output))
    position = 0
    try:
        for batch in make_loader(arrays, scaler, batch_size=128):
            if time.monotonic() >= deadline:
                raise TimeoutError("growth feature extraction horizon exceeded")
            inputs = move_batch(
                {k: batch[k] for k in ["x", "pad_mask", "full_length_batch"]}, device
            )
            mu = forward_batch(model, inputs)
            count = len(mu)
            if len(captured) != 2 or len(other) != 1:
                raise ValueError("two construct views and one mean-only expanded output required")
            features[position : position + count] = torch.stack(captured, dim=1)
            expanded[position : position + count] = other[0]
            actual[position : position + count] = mu
            position += count
            captured.clear()
            other.clear()
    finally:
        h.remove()
        g.remove()
    if position != n:
        raise ValueError("incomplete growth feature cache")
    return {"features": features, "expanded": expanded, "initial_mu": actual}


def from_features(model, data, ids):
    features = data["features"][ids]
    n = len(features)
    hidden = model.construct.project[1](features.flatten(0, 1))
    for layer in list(model.construct.project)[2:]:
        hidden = layer(hidden)
    views = torch.cat([head(hidden) for head in model.construct.heads], 1).reshape(n, 2, 3)
    return (views.mean(1) + data["expanded"][ids]) * 0.5


@torch.no_grad()
def outputs(model, data, batch_size=1024):
    n = len(data["features"])
    return torch.cat(
        [
            from_features(model, data, slice(i, min(n, i + batch_size)))
            for i in range(0, n, batch_size)
        ]
    )


def fit(model, train, probe, config, deadline):
    if "target" not in train or "target" not in probe:
        raise ValueError("fixed own-teacher train/probe targets required")
    params = train_added_rank_only(model, config["old_rank"])
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0)
    device = next(model.parameters()).device
    initial = float((outputs(model, probe) - probe["target"]).square().mean())
    best, best_epoch, best_state = initial, 0, copy.deepcopy(model.state_dict())
    generator = torch.Generator().manual_seed(config["seed"])
    n = len(train["features"])
    total = math.ceil(n / config["batch_size"]) * config["epochs"]
    step, history = 0, []
    for epoch in range(config["epochs"]):
        order = torch.randperm(n, generator=generator).to(device)
        for ids in order.split(config["batch_size"]):
            if time.monotonic() >= deadline - 60:
                model.load_state_dict(best_state)
                return {
                    "status": "INCOMPLETE",
                    "epochs": len(history),
                    "steps": step,
                    "initial_probe_mse": initial,
                    "best_probe_mse": best,
                    "best_epoch": best_epoch,
                    "history": history,
                }
            optimizer.param_groups[0]["lr"] = (
                config["lr"] * 0.5 * (1 + math.cos(math.pi * step / max(1, total - 1)))
            )
            optimizer.zero_grad(set_to_none=True)
            loss = (from_features(model, train, ids) - train["target"][ids]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite growth repair loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
        mse = float((outputs(model, probe) - probe["target"]).square().mean())
        if mse < best:
            best, best_epoch, best_state = mse, epoch + 1, copy.deepcopy(model.state_dict())
        history.append({"epoch": epoch + 1, "steps": step, "probe_teacher_mse": mse})
        print(history[-1], flush=True)
    model.load_state_dict(best_state)
    return {
        "status": "COMPLETED",
        "epochs": len(history),
        "steps": step,
        "initial_probe_mse": initial,
        "best_probe_mse": best,
        "best_epoch": best_epoch,
        "history": history,
    }
