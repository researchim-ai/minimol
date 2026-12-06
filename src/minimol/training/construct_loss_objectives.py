"""Measured-label objectives for a fixed-size ConstructReg loss comparison."""

import torch

from minimol.training.reg_assay_objectives import masked_l1_assay_kl


def objective(mu, batch, kind):
    if kind not in {"measured_mse", "author_l1kl"}:
        raise ValueError("unknown measured-label objective")
    target, mask = batch["y_raw"], batch["y_mask"].bool()
    if mu.shape != target.shape or mask.shape != mu.shape or mu.ndim != 2:
        raise ValueError("matching batch-by-assay tensors required")
    if not torch.isfinite(target[mask]).all():
        raise ValueError("observed measured labels must be finite")
    if kind == "author_l1kl":
        return masked_l1_assay_kl(mu, target, mask, alpha=1.0, beta=5.0)
    clean = torch.where(mask, target.float(), mu.detach().float())
    return (mu.float() - clean).square().sum() / mask.sum().clamp(min=1)
