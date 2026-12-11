"""Small context-conditioned stability model; targets are species-specific Saluki PC1."""

import numpy as np
import torch
from torch import nn

from minimol import mrna_runtime as regions

CONTEXTS = ["saluki_human_pc1", "saluki_mouse_pc1"]


def encode(records, splice_tracks):
    maps, mask, numeric = regions.encode(records)
    if len(splice_tracks) != len(records):
        raise ValueError("one full-transcript splice track per record required")
    extra = np.zeros((len(records), 112), np.float32)
    alphabet = {x: i for i, x in enumerate("ACGT")}
    for i, (record, track) in enumerate(zip(records, splice_tracks, strict=True)):
        track = np.asarray(track)
        lengths = [len(record[k]) for k in regions.REGIONS]
        if track.ndim != 1 or len(track) != sum(lengths) or not np.isin(track, [0, 1]).all():
            raise ValueError("binary splice track must match the complete annotated transcript")
        offset = 0
        for j, length in enumerate(lengths):
            if length:
                bins = np.arange(length) * 16 // length
                totals = np.bincount(bins, minlength=16)
                counts = np.bincount(bins, weights=track[offset : offset + length], minlength=16)
                extra[i, j * 16 : (j + 1) * 16] = counts / np.maximum(totals, 1)
            offset += length
        cds = record["cds"]
        codes = [
            alphabet[cds[k]] * 16 + alphabet[cds[k + 1]] * 4 + alphabet[cds[k + 2]]
            for k in range(0, len(cds), 3)
        ]
        extra[i, 48:] = np.bincount(codes, minlength=64) / len(codes)
    return maps, mask, np.concatenate([numeric, extra], axis=1)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = regions.Network()
        self.encoder.head[-1] = nn.Identity()
        self.annotation = nn.Sequential(nn.Linear(112, 32), nn.SiLU())
        self.condition = nn.Embedding(2, 192)
        nn.init.zeros_(self.condition.weight)
        self.heads = nn.Linear(96, 2)

    def forward(self, maps, mask, numeric, context):
        h = torch.cat(
            [self.encoder(maps, mask, numeric[:, :18]), self.annotation(numeric[:, 18:])], 1
        )
        scale, bias = self.condition(context).chunk(2, dim=1)
        h = h * (1 + torch.tanh(scale)) + bias
        return self.heads(h).gather(1, context[:, None]).squeeze(1)


def context_ids(names):
    if not isinstance(names, list) or not names or any(n not in CONTEXTS for n in names):
        raise ValueError("explicit supported Saluki species/PC1 context required")
    return np.array([CONTEXTS.index(n) for n in names], np.int64)


def predict(net, maps, mask, numeric, tasks, state):
    if len(tasks) != len(maps) or not np.isin(tasks, [0, 1]).all():
        raise ValueError("known species context required for every record")
    net.eval()
    x = (numeric - np.asarray(state["mean"])[tasks]) / np.asarray(state["scale"])[tasks]
    values = []
    with torch.inference_mode():
        for offset in range(0, len(maps), 512):
            s = slice(offset, offset + 512)
            values.extend(
                net(
                    torch.from_numpy(maps[s]),
                    torch.from_numpy(mask[s]),
                    torch.from_numpy(x[s].astype(np.float32)),
                    torch.from_numpy(tasks[s]),
                )
                .cpu()
                .numpy()
                .astype(float)
            )
    values = np.asarray(values)
    return (
        values * np.asarray(state["target_scale"])[tasks] + np.asarray(state["target_mean"])[tasks]
    )
