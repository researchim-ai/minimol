"""Train the uncached encoder suffix to a fixed dual-teacher target."""

import importlib.util
from pathlib import Path

from minimol.models.activation_lowrank import LowRankAffine
from minimol.training.lowrank_dual_teacher import fixed_target


def configure(model, block_index):
    model.requires_grad_(False).eval()
    encoder = model.expanded.primary.encoder
    if not 0 <= block_index < len(encoder.blocks) - 1:
        raise ValueError("cached block and nonempty encoder suffix required")
    block = encoder.blocks[block_index]
    for name in ["mix", "output"]:
        layer = getattr(block, name)
        if not isinstance(layer, LowRankAffine):
            raise ValueError("factorized cached-block affines required")
        layer.requires_grad_(True)
    for layer in list(encoder.blocks)[block_index + 1 :]:
        layer.requires_grad_(True)
    for layer in [
        encoder.pool,
        encoder.combine,
        model.expanded.primary.head,
        model.expanded.residual,
    ]:
        layer.requires_grad_(True)
    prefixes = tuple(
        [f"expanded.primary.encoder.blocks.{block_index}.{name}." for name in ["mix", "output"]]
        + [
            f"expanded.primary.encoder.blocks.{i}."
            for i in range(block_index + 1, len(encoder.blocks))
        ]
        + [
            "expanded.primary.encoder.pool.",
            "expanded.primary.encoder.combine.",
            "expanded.primary.head.",
            "expanded.residual.",
        ]
    )
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any(not name.startswith(prefixes) for name in names):
        raise ValueError("unexpected trainable cached-prefix parameter")
    return names, [p for p in model.parameters() if p.requires_grad]


def fit(model, train, probe, config, deadline, progress=None):
    spec = importlib.util.spec_from_file_location(
        "isolated_dual_tail_schedule", Path(__file__).with_name("lowrank_dual_teacher.py")
    )
    schedule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schedule)
    schedule.configure = configure
    return schedule.fit(model, train, probe, config, deadline, progress)


__all__ = ["configure", "fit", "fixed_target"]
