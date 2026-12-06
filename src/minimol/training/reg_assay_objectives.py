"""Masked supervised L1/assay-KL ablation, inspired by the Malinois objective."""
import math

import torch
from torch.nn import functional as F


def masked_l1_assay_kl(prediction, target, mask, *, alpha=1., beta=5.):
    if prediction.shape != target.shape or prediction.shape != mask.shape or prediction.ndim != 2:
        raise ValueError('matching batch-by-assay shapes required')
    if not all(math.isfinite(v) and v >= 0 for v in [alpha, beta]) or alpha+beta <= 0:
        raise ValueError('finite nonnegative weights with positive sum required')
    valid = mask.bool()
    pred = prediction.float()
    clean = torch.where(valid, target.float(), pred.detach())
    l1 = (pred-clean).abs().sum()/valid.sum().clamp(min=1)
    complete = valid.all(-1)
    if pred.shape[-1] >= 2 and bool(complete.any()):
        p = F.log_softmax(pred[complete], -1)
        t = F.log_softmax(clean[complete], -1)
        # Match mean reduction across objects AND assay cells, as in author loss.
        kl = F.kl_div(p, t, log_target=True, reduction='batchmean')/pred.shape[-1]
    else:
        kl = pred.sum()*0
    return (alpha*l1+beta*kl)/(alpha+beta)
