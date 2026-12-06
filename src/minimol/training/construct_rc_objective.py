"""Paired whole-construct RC supervision with an optional consistency penalty."""
import torch
from torch.nn import functional as F


def paired_rc_objective(model, batch, consistency_weight):
    """Both views retain identical activity labels; insert-only RC is not used."""
    if consistency_weight < 0:
        raise ValueError('nonnegative consistency weight required')
    full = model.construct(batch['x'], None if batch['full_length_batch'] else batch['pad_mask'])
    n = len(full)
    paired = torch.cat([full, model.reverse_construct(full)], dim=0)
    predictions = model.forward_construct(paired).float()
    direct, reverse = predictions[:n], predictions[n:]
    mask = batch['y_mask'].float()
    denominator = mask.sum().clamp(min=1)
    supervised = (((direct-batch['y_raw']).abs()+(reverse-batch['y_raw']).abs())*.5*mask).sum()/denominator
    consistency = (F.smooth_l1_loss(direct,reverse,beta=.25,reduction='none')*mask).sum()/denominator
    return supervised + consistency_weight*consistency
