"""Eval-only affine/BatchNorm folding and budgeted zero-output rank expansion."""

import copy

import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine


@torch.no_grad()
def fold_pair(layer, norm):
    if not isinstance(norm, nn.BatchNorm1d) or norm.training or not norm.track_running_stats:
        raise ValueError("eval BatchNorm with fixed running statistics required")
    if isinstance(layer, nn.Conv1d):
        output = layer.out_channels
    elif isinstance(layer, LowRankAffine) and layer.pointwise:
        output = layer.left.out_features
    else:
        raise ValueError("Conv1d or pointwise LowRankAffine required")
    if norm.num_features != output or norm.running_mean is None or norm.running_var is None:
        raise ValueError("matching output channels and running statistics required")
    if (
        not torch.isfinite(norm.running_mean).all()
        or not torch.isfinite(norm.running_var).all()
        or (norm.running_var + norm.eps <= 0).any()
    ):
        raise ValueError("finite valid BatchNorm statistics required")
    result = copy.deepcopy(layer)
    affine = result if isinstance(result, nn.Conv1d) else result.left
    gamma = norm.weight if norm.affine else torch.ones_like(norm.running_var)
    beta = norm.bias if norm.affine else torch.zeros_like(norm.running_var)
    scale = gamma * torch.rsqrt(norm.running_var + norm.eps)
    bias = torch.zeros_like(scale) if affine.bias is None else affine.bias.detach()
    folded_bias = (bias - norm.running_mean) * scale + beta
    affine.weight.mul_(scale.reshape(output, *([1] * (affine.weight.ndim - 1))))
    if affine.bias is None:
        affine.bias = nn.Parameter(folded_bias.clone(), requires_grad=affine.weight.requires_grad)
    else:
        affine.bias.copy_(folded_bias)
    return result


@torch.no_grad()
def fold_construct(source):
    if source.training or any(module.training for module in source.construct.modules()):
        raise ValueError("entire source construct must be in eval mode")
    model = copy.deepcopy(source)
    plan = []
    for name, parent in list(model.construct.named_modules()):
        children = list(parent.named_children())
        for (left, layer), (right, norm) in zip(children, children[1:]):
            if not isinstance(norm, nn.BatchNorm1d):
                continue
            if not (
                isinstance(layer, nn.Conv1d) or isinstance(layer, LowRankAffine) and layer.pointwise
            ):
                raise ValueError("unsupported affine immediately before construct BatchNorm")
            prefix = "construct." + (name + "." if name else "")
            before = sum(p.numel() for p in layer.parameters()) + sum(
                p.numel() for p in norm.parameters()
            )
            folded = fold_pair(layer, norm)
            saved = before - sum(p.numel() for p in folded.parameters())
            setattr(parent, left, folded)
            setattr(parent, right, nn.Identity())
            plan.append(
                {
                    "affine": prefix + left,
                    "normalization": prefix + right,
                    "kind": "conv1d" if isinstance(layer, nn.Conv1d) else "pointwise_lowrank",
                    "net_parameters_removed": saved,
                    "eps": norm.eps,
                }
            )
    if not plan:
        raise ValueError("no construct affine/BatchNorm pairs found")
    model.parameter_count = sum(p.numel() for p in model.parameters())
    return model.eval(), plan


@torch.no_grad()
def expand_projection(source, teacher_weight, extra_rank=4, cap=2_053_591):
    model = copy.deepcopy(source)
    old = model.construct.project[1]
    if not isinstance(old, LowRankAffine) or old.pointwise or extra_rank < 1:
        raise ValueError("valid shared factorized projection and positive extra rank required")
    incoming, outgoing, rank = old.right.in_features, old.left.out_features, old.right.out_features
    if teacher_weight.shape != (outgoing, incoming) or rank + extra_rank > min(incoming, outgoing):
        raise ValueError("matching own-teacher projection and feasible rank required")
    q, _ = torch.linalg.qr(old.right.weight.double().T, mode="reduced")
    target = teacher_weight.to(device=q.device, dtype=torch.float64)
    _, singular, vh = torch.linalg.svd(target - (target @ q) @ q.T, full_matrices=False)
    grown = LowRankAffine(incoming, outgoing, rank + extra_rank).to(old.right.weight)
    grown.right.weight[:rank].copy_(old.right.weight)
    grown.left.weight[:, :rank].copy_(old.left.weight)
    grown.left.bias.copy_(old.left.bias)
    grown.right.weight[rank:].copy_(singular[:extra_rank].sqrt()[:, None] * vh[:extra_rank])
    grown.left.weight[:, rank:].zero_()
    model.construct.project[1] = grown
    model.parameter_count = sum(p.numel() for p in model.parameters())
    if model.parameter_count > cap:
        raise ValueError("rank expansion exceeds fixed deployment cap")
    return model.eval(), {
        "old_rank": rank,
        "new_rank": rank + extra_rank,
        "added_parameters": extra_rank * (incoming + outgoing),
        "parameters": model.parameter_count,
        "initial_effective_rank_unchanged": True,
    }
