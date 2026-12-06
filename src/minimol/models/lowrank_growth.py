"""Reallocate unused scale parameters to a zero-output, larger projection rank."""

import copy

import torch
from torch import nn

from minimol.models.activation_lowrank import LowRankAffine


@torch.no_grad()
def grow_projection(source, teacher_weight, extra_rank=8):
    model = copy.deepcopy(source)
    old = model.construct.project[1]
    if not isinstance(old, LowRankAffine) or old.pointwise:
        raise ValueError("factorized shared projection required")
    incoming, outgoing, rank = old.right.in_features, old.left.out_features, old.right.out_features
    if teacher_weight.shape != (outgoing, incoming) or rank + extra_rank > min(incoming, outgoing):
        raise ValueError("matching own-teacher projection and valid added rank required")
    removed = sum(p.numel() for p in model.expanded.primary.scale_head.parameters())
    model.expanded.primary.scale_head = nn.Identity()
    # Seed genuinely new input directions, orthogonal to the current row span.
    q, _ = torch.linalg.qr(old.right.weight.detach().double().T, mode="reduced")
    target = teacher_weight.detach().to(device=q.device, dtype=torch.float64)
    residual = target - (target @ q) @ q.T
    _, singular, vh = torch.linalg.svd(residual, full_matrices=False)
    grown = LowRankAffine(incoming, outgoing, rank + extra_rank).to(old.right.weight)
    grown.right.weight[:rank].copy_(old.right.weight)
    grown.left.weight[:, :rank].copy_(old.left.weight)
    grown.left.bias.copy_(old.left.bias)
    grown.right.weight[rank:].copy_(singular[:extra_rank].sqrt()[:, None] * vh[:extra_rank])
    grown.left.weight[:, rank:].zero_()
    model.construct.project[1] = grown
    old_count = sum(p.numel() for p in source.parameters())
    count = sum(p.numel() for p in model.parameters())
    if count > old_count or count > 2_053_591:
        raise ValueError("dead-weight reallocation must not increase deployment size")
    model.parameter_count = count
    return model.eval(), {
        "old_rank": rank,
        "new_rank": rank + extra_rank,
        "unused_parameters_removed": removed,
        "new_parameters": extra_rank * (incoming + outgoing),
        "old_parameters": old_count,
        "parameters": count,
        "initial_effective_rank_unchanged": True,
    }


def train_added_rank_only(model, old_rank):
    model.requires_grad_(False).eval()
    projection = model.construct.project[1]
    right = projection.right.weight.requires_grad_(True)
    left = projection.left.weight.requires_grad_(True)
    right_mask = torch.ones_like(right)
    right_mask[:old_rank] = 0
    left_mask = torch.ones_like(left)
    left_mask[:, :old_rank] = 0
    right.register_hook(lambda gradient: gradient * right_mask)
    left.register_hook(lambda gradient: gradient * left_mask)
    return [right, left]
