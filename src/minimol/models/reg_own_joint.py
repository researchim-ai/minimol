"""Differentiable own two-encoder cross-feature model for supervised refinement."""

import torch

from minimol.models.activation_lowrank import MeanOnlyReadout
from minimol.models.reg_own_fusion import OwnFusionReg


class OwnJointReg(OwnFusionReg):
    def __init__(self, base, width=32, hidden=64):
        if not isinstance(base.expanded, MeanOnlyReadout):
            base.expanded = MeanOnlyReadout(base.expanded)
        super().__init__(base, width, hidden)
        self.requires_grad_(True)
        self.base.expanded.primary.scale_head.requires_grad_(False)

    def features(self, x, pad_mask=None):
        # Deliberately differentiable: the legacy ResidualReadout and the
        # frozen-fusion feature method both used explicit no_grad contexts.
        c, e = [], []
        hooks = [
            self.base.construct.project.register_forward_hook(
                lambda module, args, out: c.append(out)
            ),
            self.base.expanded.residual.register_forward_pre_hook(
                lambda module, args: e.append(args[0])
            ),
        ]
        try:
            a = self.base.construct(x, pad_mask)
            b = self.base.expanded(x, pad_mask)
        finally:
            for hook in hooks:
                hook.remove()
        if len(c) != 2 or len(e) != 1:
            raise ValueError("unexpected own encoder views")
        return dict(construct=(c[0] + c[1]) * 0.5, expanded=e[0], a=a, b=b)


def gradient_evidence(model):
    result = {}
    for prefix in ["base.construct.stem.", "base.expanded.primary.encoder.stem."]:
        params = [p for name, p in model.named_parameters() if name.startswith(prefix)]
        if not params or not all(p.requires_grad for p in params):
            raise ValueError("both own encoder stems must be trainable")
        norm = sum(float(p.grad.detach().float().norm()) for p in params if p.grad is not None)
        if not norm > 0 or not torch.isfinite(torch.tensor(norm)):
            raise ValueError("missing finite nonzero encoder gradient: " + prefix)
        result[prefix] = norm
    return result
