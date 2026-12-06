"""Matched cached-feature arms with both minimum-MAE and guard-constrained selection."""

import copy
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from minimol.training.reg_activity_corrector import score


class CachedHead(nn.Module):
    def __init__(self, kind, model):
        super().__init__()
        if kind not in {"plain", "conditioned", "base_only"}:
            raise ValueError("unknown cached head")
        self.kind = kind
        self.correction = model.prefix.correction if kind == "conditioned" else model.correction
        self.context = model.context if kind == "conditioned" else None

    def forward(self, features, base):
        if self.kind == "base_only":
            return base + self.correction(base)
        hidden = self.correction[0](features)
        if self.context is not None:
            hidden = hidden + self.context(base)
        return base + self.correction[2](self.correction[1](hidden))


def measure(mu, y):
    result = score(mu.cpu(), y.cpu())
    result["rmse"] = float((mu.double() - y.double()).square().mean(0).sqrt().mean())
    return result


def passes_guards(metric, reference):
    return (
        all(
            a <= b * 1.005
            for a, b in zip(metric["per_cell_mae"], reference["per_cell_mae"], strict=True)
        )
        and all(
            metric["strata_mae"][s] is not None
            and metric["strata_mae"][s] <= reference["strata_mae"][s] * 1.005
            for s in ["weak", "moderate", "strong"]
        )
        and metric["rmse"] <= reference["rmse"] * 1.005
    )


@torch.no_grad()
def evaluate(head, data):
    head.eval()
    mu = torch.cat(
        [
            head(data["features"][i : i + 8192], data["base_mu"][i : i + 8192])
            for i in range(0, len(data["y"]), 8192)
        ]
    )
    return measure(mu, data["y"]), mu


def snapshot(head, metric, epoch):
    return {
        "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "metric": copy.deepcopy(metric),
        "epoch": epoch,
    }


def fit(head, train, val, reference, config, deadline):
    device = next(head.parameters()).device
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=0.01)
    generator = torch.Generator().manual_seed(config["seed"])
    initial, _ = evaluate(head, val)
    raw = snapshot(head, initial, 0)
    guarded = snapshot(head, initial, 0) if passes_guards(initial, reference) else None
    history = []
    batches = math.ceil(len(train["y"]) / config["batch_size"])
    steps = 0
    for epoch in range(config["epochs"]):
        if time.monotonic() > deadline:
            break
        order = torch.randperm(len(train["y"]), generator=generator).to(device)
        head.train()
        completed_epoch = True
        for ids in order.split(config["batch_size"]):
            if time.monotonic() > deadline:
                completed_epoch = False
                break
            optimizer.param_groups[0]["lr"] = (
                config["lr"]
                * 0.5
                * (1 + math.cos(math.pi * steps / max(1, batches * config["epochs"] - 1)))
            )
            optimizer.zero_grad(set_to_none=True)
            mu = head(train["features"][ids], train["base_mu"][ids])
            loss = F.l1_loss(mu, train["y"][ids])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite conditioned-head loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        if not completed_epoch:
            break
        metric, _ = evaluate(head, val)
        if metric["mae"] < raw["metric"]["mae"]:
            raw = snapshot(head, metric, epoch + 1)
        if passes_guards(metric, reference) and (
            guarded is None or metric["mae"] < guarded["metric"]["mae"]
        ):
            guarded = snapshot(head, metric, epoch + 1)
        probe = train.get("probe_ids", torch.arange(min(8192, len(train["y"])), device=device))
        with torch.no_grad():
            train_mu = head(train["features"][probe], train["base_mu"][probe])
            train_metric = measure(train_mu, train["y"][probe])
        item = {
            "epoch": epoch + 1,
            "steps": steps,
            "validation": metric,
            "guards": passes_guards(metric, reference),
            "train_probe": train_metric,
        }
        history.append(item)
        print({"arm": head.kind, **item}, flush=True)
    return (
        {
            "status": "COMPLETED" if len(history) == config["epochs"] else "INCOMPLETE",
            "initial": initial,
            "epochs": len(history),
            "steps": steps,
            "history": history,
        },
        raw,
        guarded,
    )
