"""Function-preserving extra FFN capacity for a controlled compact-gene comparison."""

from torch import nn

from minimol.gene_context_model import GeneContext


class ExpandedFF(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.extra = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def forward(self, x):
        return self.base(x) + self.extra(x)


class GeneCapacity(GeneContext):
    """5,957,278 parameters, adding four zero-output FFN branches; unchanged contexts."""

    def __init__(self):
        super().__init__()
        for block in self.global_blocks:
            block.ff = ExpandedFF(block.ff)

    def load_compact(self, state):
        mapped = {k.replace(".ff.", ".ff.base."): v for k, v in state.items()}
        result = self.load_state_dict(mapped, strict=False)
        expected = {k for k in self.state_dict() if ".ff.extra." in k}
        if result.unexpected_keys or set(result.missing_keys) != expected:
            raise ValueError(
                "complete compact checkpoint with only new FFN branches missing required"
            )
