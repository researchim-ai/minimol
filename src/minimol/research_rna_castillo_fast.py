"""Length buckets and dense expansion of dilated kernels;identical learned parameterization."""

import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F

from minimol import research_rna_castillo_models as base
from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file


class FastGated(base.Gated37k):
    def __init__(self, implementation="expanded_dense"):
        super().__init__()
        if implementation not in {"native_dilated", "expanded_dense"}:
            raise ValueError("fixed equivalent convolution implementation required")
        self.implementation = implementation

    def bucket(self, x):
        if x.ndim != 3 or x.shape[1] != 4 or x.shape[2] not in {25, 50}:
            raise ValueError("homogeneous exact25/50nt bucket required")
        length = x.shape[2]
        x = F.silu(self.stem[1].norm(self.stem[0](x)))
        for gate, branch in zip(self.gates, self.branches, strict=True):
            conv = branch[0]
            if self.implementation == "expanded_dense":
                d = conv.dilation[0]
                # Differentiable zero insertion;only the original5positions are learned.
                w = F.pad(conv.weight.unsqueeze(-1), (0, d - 1)).flatten(2)[:, :, : 4 * d + 1]
                b = F.conv1d(x, w, conv.bias, padding=2 * d)
            else:
                b = conv(x)
            b = F.silu(branch[1].norm(b))
            x = x + torch.sigmoid(gate)[None, :, None] * b
        return self.head(F.pad(x, (50 - length, 0))).squeeze(1)


class FastReference(base.Reference475k):
    def bucket(self, x):
        if x.ndim != 3 or x.shape[1] != 4 or x.shape[2] not in {25, 50}:
            raise ValueError("homogeneous exact25/50nt bucket required")
        length = x.shape[2]
        for conv in self.convs:
            x = F.relu(conv(F.pad(x, (3, 4))))
        x = F.pad(x, (50 - length, 0))
        return self.head(x.transpose(1, 2).reshape(len(x), 6000)).squeeze(1)


def build(family, seed, implementation="expanded_dense"):
    if family not in base.FAMILIES:
        raise ValueError("fixed RNA families required")
    torch.manual_seed(seed)
    net = FastGated(implementation) if family == "gated37k" else FastReference()
    for layer in net.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net


def profile(out):
    base.setup("cuda:0")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    rows = []
    for family in base.FAMILIES:
        for implementation in (
            ["native_dilated", "expanded_dense"] if family == "gated37k" else ["native_dense"]
        ):
            for batch in [1024, 2048]:
                for length in [25, 50]:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    net = build(family, 11, implementation).to("cuda:0")
                    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
                    x = torch.zeros(batch, 4, length, device="cuda:0")
                    x[:, 0] = 1
                    y = torch.zeros(batch, device="cuda:0")
                    for i in range(11):
                        if i == 3:
                            torch.cuda.synchronize()
                            start = time.monotonic()
                        optimizer.zero_grad(set_to_none=True)
                        nn.functional.mse_loss(net.bucket(x), y).backward()
                        optimizer.step()
                    torch.cuda.synchronize()
                    seconds = time.monotonic() - start
                    rows.append(
                        dict(
                            family=family,
                            implementation=implementation,
                            batch=batch,
                            length=length,
                            seconds_per_step=seconds / 8,
                            examples_per_second=8 * batch / seconds,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            parameters=sum(p.numel() for p in net.parameters()),
                        )
                    )
                    del net, optimizer, x, y
    speed = {}
    for family in base.FAMILIES:
        for batch in [1024, 2048]:
            options = {
                r["implementation"] for r in rows if r["family"] == family and r["batch"] == batch
            }
            choices = {
                impl: 1
                / sum(
                    (1 / 3 if length == 25 else 2 / 3)
                    / next(
                        r["examples_per_second"]
                        for r in rows
                        if r["family"] == family
                        and r["batch"] == batch
                        and r["implementation"] == impl
                        and r["length"] == length
                    )
                    for length in [25, 50]
                )
                for impl in options
            }
            implementation = max(choices, key=choices.get)
            speed[(family, batch)] = (implementation, choices[implementation])
    batch = (
        2048
        if all(speed[(f, 2048)][1] >= 1.1 * speed[(f, 1024)][1] for f in base.FAMILIES)
        else 1024
    )
    result = dict(
        schema="minimol_rna_castillo_bucket_profile_v1",
        status="SYNTHETIC_TRAINING_PROFILE_COMPLETE",
        rows=rows,
        chosen_batch=batch,
        implementations={f: speed[(f, batch)][0] for f in base.FAMILIES},
        rule="harmonicthroughput1/3N25+2/3N50;fastest equivalentkernel;2048onlyif>=10%gainforBOTH",
        study_data_or_targets_read=False,
        synthetic_models_discarded=True,
        code_sha256=sha256_file(__file__),
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    profile(args.out)


if __name__ == "__main__":
    main()
