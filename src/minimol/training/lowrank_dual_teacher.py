"""Fixed dual-teacher distillation into two existing cached encoder affine layers."""

import copy
import math
import time

import torch

from minimol.models.activation_lowrank import LowRankAffine
from minimol.training.lowrank_branch_fit import from_features, outputs


def configure(model, block_index):
    model.requires_grad_(False).eval()
    prefix = f"expanded.primary.encoder.blocks.{block_index}."
    for name in ["mix", "output"]:
        layer = model.get_submodule(prefix + name)
        if not isinstance(layer, LowRankAffine):
            raise ValueError("two existing factorized affine layers required")
        layer.requires_grad_(True)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    allowed = (prefix + "mix.", prefix + "output.")
    if not names or any(not name.startswith(allowed) for name in names):
        raise ValueError("unexpected trainable prefix")
    return names, [p for p in model.parameters() if p.requires_grad]


def fixed_target(own, published):
    if own.shape != published.shape or own.ndim != 2 or own.shape[1] != 3:
        raise ValueError("matching Nx3 teacher outputs required")
    if not torch.isfinite(own).all() or not torch.isfinite(published).all():
        raise ValueError("finite teacher outputs required")
    # Constants declared before evaluation; no labels or activity gating here.
    return (own.detach() + published.detach()) * 0.5


def fit(model, train, probe, config, deadline, progress=None):
    names, params = configure(model, config["block_index"])
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0)
    device = next(model.parameters()).device
    index = config["block_index"]
    batch = config["batch_size"]

    @torch.no_grad()
    def probe_loss():
        return float((outputs(model, probe, index, batch) - probe["target"]).square().mean())

    best = initial = probe_loss()
    best_state, best_epoch = copy.deepcopy(model.state_dict()), 0
    generator = torch.Generator().manual_seed(config["seed"])
    n = len(train["initial_mu"])
    total = math.ceil(n / batch) * config["epochs"]
    step, history = 0, []
    for epoch in range(config["epochs"]):
        order = torch.randperm(n, generator=generator).to(device)
        for ids in order.split(batch):
            if time.monotonic() >= deadline - 70:
                model.load_state_dict(best_state)
                return dict(
                    status="INCOMPLETE",
                    steps=step,
                    best_epoch=best_epoch,
                    initial_probe_mse=initial,
                    best_probe_mse=best,
                    history=history,
                    trainable_names=names,
                )
            optimizer.param_groups[0]["lr"] = (
                config["lr"] * 0.5 * (1 + math.cos(math.pi * step / max(1, total - 1)))
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = from_features(model, train, ids, index)
            loss = (prediction - train["target"][ids]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite distillation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
        value = probe_loss()
        if value < best:
            best, best_epoch, best_state = value, epoch + 1, copy.deepcopy(model.state_dict())
        record = dict(epoch=epoch + 1, steps=step, probe_teacher_mse=value)
        history.append(record)
        if progress:
            progress(record)
        print(record, flush=True)
    model.load_state_dict(best_state)
    return dict(
        status="COMPLETED",
        steps=step,
        epochs=len(history),
        best_epoch=best_epoch,
        initial_probe_mse=initial,
        best_probe_mse=best,
        history=history,
        trainable_names=names,
        trainable_parameters=sum(p.numel() for p in params),
    )
