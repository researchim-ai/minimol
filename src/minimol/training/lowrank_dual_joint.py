"""Fixed-feature joint construct-readout and expanded-encoder-tail distillation."""

import importlib.util
from pathlib import Path

import torch

from minimol.training import lowrank_branch_fit as branch
from minimol.training import lowrank_dual_tail as tail
from minimol.training.lowrank_dual_teacher import fixed_target


def configure(model, block_index):
    tail.configure(model, block_index)
    for layer in list(model.construct.project)[1:]:
        layer.requires_grad_(True)
    model.construct.heads.requires_grad_(True)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    return names, [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def extract(model, arrays, scaler, device, block_index, deadline):
    width = model.construct.project[1].right.in_features
    features = torch.empty(len(arrays["y"]), 2, width, device=device)
    calls = []
    position = 0

    def capture(module, args):
        nonlocal position
        calls.append(args[0].detach())
        if len(calls) == 2:
            n = len(calls[0])
            features[position : position + n] = torch.stack(calls, dim=1)
            position += n
            calls.clear()

    hook = model.construct.project[1].register_forward_pre_hook(capture)
    try:
        data = branch.extract(model, arrays, scaler, device, block_index, deadline)
    finally:
        hook.remove()
    if calls or position != len(features):
        raise ValueError("incomplete two-view construct feature cache")
    data["construct_features"] = features
    return data


def from_features(model, data, ids, block_index):
    # Branch expression retains the constant old construct. Replace it by the
    # freshly computed projection/readout of the same frozen convolution features.
    base = branch.from_features(model, data, ids, block_index)
    features = data["construct_features"][ids]
    n = len(features)
    hidden = model.construct.project[1](features.flatten(0, 1))
    for layer in list(model.construct.project)[2:]:
        hidden = layer(hidden)
    views = torch.cat([head(hidden) for head in model.construct.heads], 1).reshape(n, 2, 3)
    return base + 0.5 * (views.mean(1) - data["construct_mu"][ids])


@torch.no_grad()
def outputs(model, data, block_index, batch_size=128):
    n = len(data["initial_mu"])
    return torch.cat(
        [
            from_features(model, data, slice(i, min(n, i + batch_size)), block_index)
            for i in range(0, n, batch_size)
        ]
    )


def fit(model, train, probe, config, deadline, progress=None):
    spec = importlib.util.spec_from_file_location(
        "isolated_dual_joint_schedule", Path(__file__).with_name("lowrank_dual_teacher.py")
    )
    schedule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schedule)
    schedule.configure = configure
    schedule.from_features = from_features
    schedule.outputs = outputs
    return schedule.fit(model, train, probe, config, deadline, progress)


__all__ = ["configure", "extract", "from_features", "outputs", "fit", "fixed_target"]
