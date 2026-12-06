"""Compact measured-effect model: direct edit map or matched paired-activity baseline."""
import torch
from torch import nn
from torch.nn import functional as F

from minimol.models.reg_gated import GatedReg


class EditRegressor(nn.Module):
    def __init__(self, edit_contexts, activity_contexts, mode='map'):
        super().__init__()
        if mode not in {'map', 'paired'}:
            raise ValueError('map or paired mode required')
        base = GatedReg(n_assays=len(activity_contexts))
        self.encoder, self.activity_head = base.encoder, base.head
        self.mode = mode
        self.edit_contexts, self.activity_contexts = list(edit_contexts), list(activity_contexts)
        self.context_embedding = nn.Embedding(len(edit_contexts), 16)
        if mode == 'map':
            self.local = nn.Conv1d(144, 32, 1)
            self.global_projection = nn.Linear(144, 32)
            self.alt_embedding = nn.Embedding(4, 16)
            self.edit_head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))
            last = self.edit_head[-1]
        else:
            self.pair_head = nn.Sequential(nn.Linear(160, 64), nn.SiLU(), nn.Linear(64, 2))
            last = self.pair_head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        if self.parameter_count > 1000000:
            raise ValueError('one-million-parameter deployment cap exceeded')

    def features(self, x, pad_mask=None):
        """Same pretrained encoder/pooling, with its position map exposed in one pass."""
        if x.ndim != 3 or x.shape[1] != 5 or x.shape[-1] < 4:
            raise ValueError('batch x 5 channels x at least four DNA bases required')
        if pad_mask is not None:
            pad_mask = pad_mask.bool()
            lengths = pad_mask.sum(-1)
            expected = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
            if bool((lengths < 4).any()) or not torch.equal(pad_mask, expected):
                raise ValueError('at least four right-contiguous valid bases required')
            x = x.masked_fill(~pad_mask[:, None], 0.)
        hidden = self.encoder.stem(x, pad_mask)
        for block in self.encoder.blocks:
            hidden = block(hidden, pad_mask)
        batch, _, width = hidden.shape
        valid = (torch.ones(batch, width, dtype=torch.bool, device=x.device)
                 if pad_mask is None else pad_mask.bool())
        lengths = valid.sum(-1).clamp(min=1)
        bins = (torch.arange(width, device=x.device)[None] * self.encoder.n_bins
                // lengths[:, None]).clamp(max=self.encoder.n_bins-1)
        pieces = []
        for i in range(self.encoder.n_bins):
            selected = valid & (bins == i)
            pooled = torch.nan_to_num(self.encoder.pool(hidden, selected), nan=0.)
            pieces.append(pooled.masked_fill(~selected.any(-1)[:, None], 0.))
        return hidden, self.encoder.combine(torch.cat(pieces, -1))

    def activity(self, x, contexts):
        _, pooled = self.features(x)
        return self.activity_head(pooled).squeeze(-1).gather(1, contexts[:, None]).squeeze(1)

    def edit_map(self, x, context, pad_mask=None):
        if self.mode != 'map':
            raise ValueError('paired baseline has no amortized edit map')
        hidden, pooled = self.features(x, pad_mask)
        batch, _, width = hidden.shape
        local = self.local(hidden).transpose(1, 2)[:, :, None].expand(-1, -1, 4, -1)
        global_h = self.global_projection(pooled)[:, None, None].expand(-1, width, 4, -1)
        ctx = self.context_embedding(context)[:, None, None].expand(-1, width, 4, -1)
        alt = self.alt_embedding.weight[None, None].expand(batch, width, -1, -1)
        output = self.edit_head(torch.cat([local, global_h, ctx, alt], -1))
        ref = x[:, :4].argmax(1)
        delta = output[..., 0] - output[..., 0].gather(2, ref[..., None])
        sigma = .05 + F.softplus(output[..., 1])
        identity = F.one_hot(ref, 4).bool()
        valid = (x[:, 4] < .5) if pad_mask is None else pad_mask.bool() & (x[:, 4] < .5)
        delta = delta.masked_fill(~valid[..., None] | identity, 0.)
        sigma = sigma.masked_fill(~valid[..., None] | identity, 0.)
        return delta, sigma

    def _pair_scores(self, x, context):
        _, pooled = self.features(x)
        output = self.pair_head(torch.cat([pooled, self.context_embedding(context)], -1))
        return output[:, 0], .05 + F.softplus(output[:, 1])

    def effects(self, reference, context, positions, alternatives, chunk_size=128):
        """One parent per call; output normalized deltas for the requested measured SNVs."""
        if len(reference) != 1 or context.shape != (1,):
            raise ValueError('one reference/context per variant pool required')
        if (positions.ndim != 1 or alternatives.shape != positions.shape or not len(positions)
                or chunk_size < 1 or bool(((positions < 0) | (positions >= reference.shape[-1])).any())
                or bool(((alternatives < 0) | (alternatives > 3)).any())):
            raise ValueError('nonempty aligned valid single-base edits required')
        if bool((reference[0, 4, positions] > .5).any()):
            raise ValueError('cannot edit an unknown reference base')
        if self.mode == 'map':
            mu, sigma = self.edit_map(reference, context)
            return mu[0, positions, alternatives], sigma[0, positions, alternatives]
        ref_mu, ref_sigma = self._pair_scores(reference, context)
        mus, sigmas = [], []
        for start in range(0, len(positions), chunk_size):
            pos, alt = positions[start:start+chunk_size], alternatives[start:start+chunk_size]
            mutants = reference.expand(len(pos), -1, -1).clone()
            index = torch.arange(len(pos), device=reference.device)
            mutants[index, :, pos] = 0.
            mutants[index, alt, pos] = 1.
            mu, sigma = self._pair_scores(mutants, context.expand(len(pos)))
            same = reference[0, :4, pos].argmax(0) == alt
            mus.append((mu - ref_mu).masked_fill(same, 0.))
            sigmas.append(torch.sqrt(sigma.square() + ref_sigma.square()).masked_fill(same, 0.))
        return torch.cat(mus), torch.cat(sigmas)
