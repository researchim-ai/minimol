"""Train-input-only BatchNorm refresh for an independently evaluated EMA model."""
import torch
from torch import nn

from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch


@torch.no_grad()
def refresh_batchnorm(model, batches, device):
    """Keep dropout/RC inference behavior; update only BN buffers, never weights."""
    states = {module: module.training for module in model.modules()}
    norms = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    if not norms:
        raise ValueError('no BatchNorm layers to refresh')
    momenta = {module: module.momentum for module in norms}
    count = 0
    try:
        model.eval()
        for module in norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()
        for batch in batches:
            # Deliberately strip labels/weights before device transfer.
            inputs = {key: batch[key] for key in ['x', 'pad_mask', 'full_length_batch']}
            forward_batch(model, move_batch(inputs, device))
            count += len(batch['x'])
        if count == 0:
            raise ValueError('nonempty train inputs required')
    finally:
        for module, training in states.items():
            module.training = training
        for module, momentum in momenta.items():
            module.momentum = momentum
    return count
