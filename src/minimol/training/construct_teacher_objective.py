"""Teacher-dominant regression objective; measured labels remain a weak anchor."""
from torch.nn import functional as F


def objective(mu,batch):
    mask = batch['y_mask'].float()
    denominator = mask.sum().clamp(min=1)
    teacher = batch['teacher_mu'].detach().float()
    imitation = ((mu.float()-teacher).square()*mask).sum()/denominator
    anchor = (F.smooth_l1_loss(mu.float(),batch['y_raw'],beta=.5,reduction='none')*mask).sum()/denominator
    return imitation+.1*anchor
