"""Independently implemented train-activation-weighted affine compression."""

import copy
import heapq

import torch
from torch import nn


class MeanOnlyReadout(nn.Module):
    """Same fitted mean function as ResidualReadout, with encoder gradients enabled."""

    def __init__(self, source):
        super().__init__()
        if source.basis != "summary":
            raise ValueError("summary readout required")
        self.primary = copy.deepcopy(source.primary)
        self.residual = copy.deepcopy(source.residual)

    def forward(self, x, pad_mask=None):
        pooled = self.primary.encoder(x, pad_mask)
        return self.primary.head(pooled).squeeze(-1) + self.residual(pooled)


def eligible(model):
    result = {}
    for name, module in model.named_modules():
        affine = isinstance(module, nn.Linear)
        pointwise = (
            isinstance(module, nn.Conv1d)
            and module.groups == 1
            and module.kernel_size == (1,)
            and module.stride == (1,)
            and module.padding == (0,)
        )
        if (affine or pointwise) and min(module.weight.shape[:2]) >= 32:
            result[name] = module
    return result


class Moments:
    def __init__(self, width, device):
        self.count = 0
        self.sum = torch.zeros(width, device=device)
        self.gram = torch.zeros(width, width, device=device)

    @torch.no_grad()
    def add(self, x, pointwise=False):
        if pointwise:
            # Both RC calls are retained. Fixed spatial subsampling bounds cost.
            positions = torch.linspace(
                0, x.shape[-1] - 1, min(16, x.shape[-1]), device=x.device
            ).long()
            x = x.index_select(-1, positions).transpose(1, 2)
        x = x.reshape(-1, x.shape[-1]).float()
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite calibration activation")
        self.count += len(x)
        self.sum.add_(x.sum(0))
        self.gram.addmm_(x.T, x)


@torch.no_grad()
def decompose(module, moments, ridge=1e-4):
    if moments.count < 2:
        raise ValueError("observed train activations required")
    weight = module.weight.detach().flatten(1).double()
    mean = (moments.sum / moments.count).double()
    cov = moments.gram.double() / moments.count - mean[:, None] * mean[None, :]
    cov = (cov + cov.T) * 0.5
    regularizer = max(float(cov.diagonal().mean()) * ridge, 1e-8)
    cov.diagonal().add_(regularizer)
    chol = torch.linalg.cholesky(cov)
    u, values, vh = torch.linalg.svd(weight @ chol, full_matrices=False)
    inverse_right = torch.linalg.solve_triangular(chol.T, vh.T, upper=True).T
    energy = float(values.square().sum())
    out, incoming = weight.shape
    dense = module.weight.numel() + (0 if module.bias is None else module.bias.numel())
    options = []
    for rank in range(8, min(incoming, out) + 1, 8):
        cost = rank * (incoming + out) + out  # mean correction always needs bias
        if cost < dense:
            options.append(
                {
                    "rank": rank,
                    "parameters": cost,
                    "relative_error": float(values[rank:].square().sum()) / max(energy, 1e-30),
                }
            )
    options.append({"rank": None, "parameters": dense, "relative_error": 0.0})
    return {
        "u": u,
        "s": values,
        "right": inverse_right,
        "mean": mean,
        "options": options,
        "ridge": regularizer,
        "activation_rows": moments.count,
    }


def allocate(spectra, original_parameters, cap):
    """Greedy prefix rank upgrades by local relative-error reduction per parameter.

    This is a deterministic heuristic, not a global output-loss optimum.
    """
    fixed = original_parameters - sum(s["options"][-1]["parameters"] for s in spectra.values())
    indices = {name: 0 for name in spectra}
    used = fixed + sum(s["options"][0]["parameters"] for s in spectra.values())
    if used > cap:
        raise ValueError("parameter cap impossible with declared minimum ranks")
    heap = []

    def offer(name):
        options = spectra[name]["options"]
        index = indices[name]
        if index + 1 < len(options):
            old, new = options[index : index + 2]
            cost = new["parameters"] - old["parameters"]
            gain = old["relative_error"] - new["relative_error"]
            heapq.heappush(heap, (-gain / cost, name, cost))

    for name in spectra:
        offer(name)
    while heap:
        _, name, cost = heapq.heappop(heap)
        if used + cost <= cap:
            used += cost
            indices[name] += 1
            offer(name)
    return {name: spectra[name]["options"][i] for name, i in indices.items()}, used


class LowRankAffine(nn.Module):
    def __init__(self, incoming, outgoing, rank, pointwise=False):
        super().__init__()
        self.pointwise = pointwise
        self.right = nn.Linear(incoming, rank, bias=False)
        self.left = nn.Linear(rank, outgoing, bias=True)

    def forward(self, x):
        if self.pointwise:
            x = x.transpose(1, 2)
        result = self.left(self.right(x))
        return result.transpose(1, 2) if self.pointwise else result


@torch.no_grad()
def factorize(module, spectrum, rank):
    weight = module.weight.detach().flatten(1)
    out, incoming = weight.shape
    if not 1 <= rank <= min(incoming, out):
        raise ValueError("rank out of range")
    result = LowRankAffine(incoming, out, rank, isinstance(module, nn.Conv1d)).to(weight)
    root = spectrum["s"][:rank].sqrt()
    left = spectrum["u"][:, :rank] * root[None]
    right = root[:, None] * spectrum["right"][:rank]
    bias = torch.zeros(out, device=weight.device, dtype=torch.float64)
    if module.bias is not None:
        bias = module.bias.detach().double()
    bias = bias + (weight.double() - left @ right) @ spectrum["mean"]
    result.right.weight.copy_(right)
    result.left.weight.copy_(left)
    result.left.bias.copy_(bias)
    return result


def replace(model, name, module):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)
