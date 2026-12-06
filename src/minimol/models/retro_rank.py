"""Compact option-conditioned retrosynthesis ranker prototype, not trained weights."""
import torch
from torch import nn


class RetroRank(nn.Module):
    """Shared molecular fingerprint encoder; variable option count and explicit abstain.

    Fingerprints summarize product and precursor sets. Features encode task/option
    context, not hidden routes or verifier answers. Choice probabilities rank the
    supplied candidates; they are not calibrated probabilities of lab success.
    """
    def __init__(self, fp_size=2048, context_size=16, option_size=16):
        super().__init__()
        self.fp_size, self.context_size, self.option_size = fp_size, context_size, option_size
        self.encoder = nn.Sequential(nn.Linear(fp_size,512),nn.GELU(),nn.LayerNorm(512),
                                     nn.Linear(512,256),nn.GELU(),nn.LayerNorm(256))
        self.score = nn.Sequential(nn.Linear(256*3+context_size+option_size,256),nn.GELU(),
                                   nn.Dropout(.1),nn.Linear(256,64),nn.GELU(),nn.Linear(64,1))
        self.parameter_count = sum(p.numel() for p in self.parameters())

    def forward(self, target_fp, option_fp, context, option_features, valid):
        if (target_fp.ndim!=2 or option_fp.ndim!=3 or target_fp.shape[1]!=self.fp_size
                or option_fp.shape[0]!=len(target_fp) or option_fp.shape[2]!=self.fp_size
                or option_fp.shape[1]<1):
            raise ValueError('matching product and nonempty candidate fingerprint dimensions required')
        batch, count = option_fp.shape[:2]
        if (context.shape!=(batch,self.context_size) or option_features.shape!=(batch,count,self.option_size)
                or valid.shape!=(batch,count) or valid.dtype!=torch.bool):
            raise ValueError('context, option features and boolean validity mask must align')
        if any(not bool(torch.isfinite(x).all()) for x in [target_fp,option_fp,context,option_features]):
            raise ValueError('finite features required')
        target = self.encoder(target_fp)[:,None,:].expand(-1,count,-1)
        option = self.encoder(option_fp)
        features = torch.cat([target,option,target-option,context[:,None,:].expand(-1,count,-1),option_features],dim=-1)
        return self.score(features).squeeze(-1).masked_fill(~valid,-torch.inf)

    @torch.no_grad()
    def choose(self, target_fp, option_fp, context, option_features, valid):
        if self.training:
            raise ValueError('choice inference requires eval mode')
        logits = self(target_fp,option_fp,context,option_features,valid)
        abstain = ~valid.any(-1)
        safe = logits.masked_fill(abstain[:,None],0.)
        probability = safe.softmax(-1).masked_fill(~valid,0.)
        selected = probability.argmax(-1).masked_fill(abstain,-1)
        return {'option_index':selected, 'choice_probability':probability, 'abstain':abstain}
