"""Train-only rank growth inside an existing multiscale encoder branch."""

import copy
import importlib.util
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from minimol.models.activation_lowrank import LowRankAffine, replace
from minimol.models.reg_expanded import MultiscaleExpansion
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader


@torch.no_grad()
def grow_branch(source, teacher_weight, layer_name, extra_rank, cap):
    model = copy.deepcopy(source)
    old = model.get_submodule(layer_name)
    if not isinstance(old, LowRankAffine) or not old.pointwise or extra_rank < 1:
        raise ValueError("factorized pointwise encoder layer required")
    incoming, outgoing, rank = old.right.in_features, old.left.out_features, old.right.out_features
    if teacher_weight.flatten(1).shape != (outgoing, incoming) or rank + extra_rank > min(
        incoming, outgoing
    ):
        raise ValueError("matching own-teacher layer and feasible rank required")
    q, _ = torch.linalg.qr(old.right.weight.double().T, mode="reduced")
    target = teacher_weight.detach().flatten(1).to(q)
    _, s, vh = torch.linalg.svd(target - (target @ q) @ q.T, full_matrices=False)
    new = LowRankAffine(incoming, outgoing, rank + extra_rank, True).to(old.right.weight)
    new.right.weight[:rank].copy_(old.right.weight)
    new.left.weight[:, :rank].copy_(old.left.weight)
    new.left.bias.copy_(old.left.bias)
    new.right.weight[rank:].copy_(s[:extra_rank].sqrt()[:, None] * vh[:extra_rank])
    new.left.weight[:, rank:].zero_()
    replace(model, layer_name, new)
    model.parameter_count = sum(p.numel() for p in model.parameters())
    if model.parameter_count > cap:
        raise ValueError("encoder branch exceeds fixed parameter cap")
    return model.eval(), {
        "layer": layer_name,
        "old_rank": rank,
        "new_rank": rank + extra_rank,
        "added_parameters": extra_rank * (incoming + outgoing),
        "parameters": model.parameter_count,
        "initial_effective_rank_unchanged": True,
    }


def train_added_only(model, layer_name, old_rank):
    model.requires_grad_(False).eval()
    layer = model.get_submodule(layer_name)
    if not 0 < old_rank < layer.right.out_features:
        raise ValueError("valid original rank and added directions required")
    right, left = layer.right.weight.requires_grad_(True), layer.left.weight.requires_grad_(True)
    rm, lm = torch.ones_like(right), torch.ones_like(left)
    rm[:old_rank] = 0
    lm[:, :old_rank] = 0
    right.register_hook(lambda grad: grad * rm)
    left.register_hook(lambda grad: grad * lm)
    return [right, left]


@torch.no_grad()
def extract(model, arrays, scaler, device, block_index, deadline):
    model.eval()
    block = model.expanded.primary.encoder.blocks[block_index]
    if not isinstance(block, MultiscaleExpansion):
        raise ValueError("multiscale encoder branch required")
    n, width = len(arrays["y"]), 200
    cache = {
        "mix_input": torch.zeros(n, block.mix.right.in_features, width, device=device),
        "skip": torch.zeros(n, block.output.left.out_features, width, device=device),
        "valid": torch.zeros(n, width, dtype=torch.bool, device=device),
        "construct_mu": torch.empty(n, 3, device=device),
        "initial_mu": torch.empty(n, 3, device=device),
    }
    mixed, skip, construct = [], [], []
    hooks = [
        block.mix.register_forward_pre_hook(lambda module, args: mixed.append(args[0])),
        block.register_forward_pre_hook(lambda module, args: skip.append(args[0])),
        model.construct.register_forward_hook(lambda module, args, out: construct.append(out)),
    ]
    position = 0
    try:
        for batch in make_loader(arrays, scaler, batch_size=128):
            if time.monotonic() >= deadline:
                raise TimeoutError("branch cache budget exceeded")
            inputs = move_batch(
                {k: batch[k] for k in ["x", "pad_mask", "full_length_batch"]}, device
            )
            mu = forward_batch(model, inputs)
            if len(mixed) != 1 or len(skip) != 1 or len(construct) != 1:
                raise ValueError("unexpected branch calls")
            count, length = len(mu), mixed[0].shape[-1]
            if length > width:
                raise ValueError("no truncation of encoder activations allowed")
            span = slice(position, position + count)
            cache["mix_input"][span, :, :length] = mixed[0]
            cache["skip"][span, :, :length] = skip[0]
            cache["valid"][span, :length] = inputs["pad_mask"]
            cache["construct_mu"][span] = construct[0]
            cache["initial_mu"][span] = mu
            position += count
            mixed.clear()
            skip.clear()
            construct.clear()
    finally:
        for hook in hooks:
            hook.remove()
    if position != n:
        raise ValueError("incomplete branch cache")
    return cache


def from_features(model, data, ids, block_index):
    encoder = model.expanded.primary.encoder
    block = encoder.blocks[block_index]
    if model.training or block.drop.training:
        raise ValueError("cached branch requires eval dropout")
    valid = data["valid"][ids]
    a, b = block.mix(data["mix_input"][ids]).chunk(2, dim=1)
    hidden = data["skip"][ids] + block.output(F.silu(a) * torch.sigmoid(b))
    hidden = hidden.masked_fill(~valid[:, None], 0)
    mask = None if bool(valid.all()) else valid
    for layer in list(encoder.blocks)[block_index + 1 :]:
        hidden = layer(hidden, mask)
    lengths = valid.sum(-1)
    bins = torch.div(
        torch.arange(hidden.shape[-1], device=hidden.device)[None] * 4,
        lengths[:, None],
        rounding_mode="floor",
    ).clamp(max=3)
    pooled = []
    for i in range(4):
        subset = valid & (bins == i)
        if bool(subset.any()):
            part = torch.nan_to_num(encoder.pool(hidden, subset), nan=0.0)
            part = part.masked_fill(~subset.any(-1)[:, None], 0)
        else:
            part = hidden.new_zeros(len(hidden), hidden.shape[1])
        pooled.append(part)
    features = encoder.combine(torch.cat(pooled, dim=1))
    expanded = model.expanded.primary.head(features).squeeze(-1) + model.expanded.residual(features)
    return (data["construct_mu"][ids] + expanded) * 0.5


@torch.no_grad()
def outputs(model, data, block_index, batch_size=128):
    n = len(data["initial_mu"])
    return torch.cat(
        [
            from_features(model, data, slice(i, min(n, i + batch_size)), block_index)
            for i in range(0, n, batch_size)
        ]
    )


def fit(model, train, probe, config, deadline):
    # Isolated module namespace reuses the frozen, already-tested optimization
    # schedule. No globals of the imported package are modified.
    spec = importlib.util.spec_from_file_location(
        "branch_cached_schedule", Path(__file__).with_name("lowrank_growth_fit.py")
    )
    schedule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schedule)
    schedule.train_added_rank_only = lambda m, r: train_added_only(m, config["layer"], r)
    schedule.from_features = lambda m, d, ids: from_features(m, d, ids, config["block_index"])
    schedule.outputs = lambda m, d: outputs(m, d, config["block_index"], config["batch_size"])
    # The shared schedule uses len(train['features']); this is a zero-copy alias.
    train = dict(train, features=train["initial_mu"])
    probe = dict(probe, features=probe["initial_mu"])
    return schedule.fit(model, train, probe, config, deadline)
