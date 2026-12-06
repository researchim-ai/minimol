"""Fresh construct-aware staged CNN, independently implemented (no teacher weights)."""
import ast
from pathlib import Path

import torch
from torch import nn

CONSTANTS = Path('artifacts/specialist_sources_v1/boda2/boda/common/constants.py')
VARIANTS = {'construct_2m': ((128,192,256),2,384), 'construct_4m': ((160,224,320),3,512)}


def reporter_flanks(path=CONSTANTS):
    """Read two published sequence literals as data, without executing source code."""
    found = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node,ast.Assign):
            for name in node.targets:
                if isinstance(name,ast.Name) and name.id in {'MPRA_UPSTREAM','MPRA_DOWNSTREAM'}:
                    found[name.id] = ast.literal_eval(node.value)
    values = [found[k] for k in ['MPRA_UPSTREAM','MPRA_DOWNSTREAM']]
    if any(len(v)!=300 or set(v)-set('ACGT') for v in values):
        raise ValueError('two pinned 300bp reporter flanks required')
    return values


def encode(text):
    return torch.tensor([[float(base==symbol) for base in text] for symbol in 'ACGTN'])


class StagedBlock(nn.Module):
    def __init__(self, incoming, outgoing, expansion, dilation):
        super().__init__()
        hidden = outgoing*expansion
        self.branch = nn.Sequential(nn.Conv1d(incoming,hidden,1,bias=False),nn.BatchNorm1d(hidden),nn.SiLU(),
            nn.Conv1d(hidden,hidden,7,padding=3*dilation,dilation=dilation,groups=hidden,bias=False),
            nn.BatchNorm1d(hidden),nn.SiLU(),nn.Dropout(.1),
            nn.Conv1d(hidden,outgoing,1,bias=False),nn.BatchNorm1d(outgoing))
        self.skip = nn.Identity() if incoming==outgoing else nn.Sequential(
            nn.Conv1d(incoming,outgoing,1,bias=False),nn.BatchNorm1d(outgoing))
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self,x):
        return torch.nn.functional.silu(self.skip(x)+self.branch(x))


class ConstructRegV2(nn.Module):
    def __init__(self, recipe='construct_2m', flanks=None):
        super().__init__()
        if recipe not in VARIANTS:
            raise ValueError('unknown construct family size')
        widths, expansion, projection = VARIANTS[recipe]
        flanks = reporter_flanks() if flanks is None else flanks
        if len(flanks)!=2 or any(len(v)!=300 or set(v)-set('ACGT') for v in flanks):
            raise ValueError('two 300bp DNA flanks required')
        self.register_buffer('left',encode(flanks[0]))
        self.register_buffer('right',encode(flanks[1]))
        self.recipe = recipe
        self.stem = nn.Sequential(nn.Conv1d(6,widths[0],19,padding=9,bias=False),nn.BatchNorm1d(widths[0]),nn.SiLU())
        stages = []
        incoming = widths[0]
        for outgoing,dilation in zip(widths,[1,2,4],strict=True):
            stages.extend([StagedBlock(incoming,outgoing,expansion,dilation),
                           StagedBlock(outgoing,outgoing,expansion,dilation),nn.MaxPool1d(2)])
            incoming = outgoing
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.project = nn.Sequential(nn.Flatten(1),nn.Linear(widths[-1]*8,projection),nn.LayerNorm(projection),nn.GELU())
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(projection,64),nn.GELU(),
            nn.Linear(64,64),nn.GELU(),nn.Linear(64,1)) for _ in range(3))
        for head in self.heads:
            nn.init.normal_(head[-1].weight,std=.001)
            nn.init.zeros_(head[-1].bias)
        self.parameter_count = sum(p.numel() for p in self.parameters())
        self.encoder_receptive_field = 278

    def construct(self,x,mask=None):
        if x.ndim!=3 or x.shape[1]!=5 or not 1<=x.shape[2]<=200:
            raise ValueError('five-channel inserts up to 200bp required')
        b,_,width = x.shape
        valid = torch.ones(b,width,dtype=torch.bool,device=x.device) if mask is None else mask.bool()
        if valid.shape!=(b,width):
            raise ValueError('mask shape mismatch')
        lengths = valid.sum(-1)
        if bool((lengths<1).any()) or not torch.equal(valid,torch.arange(width,device=x.device)[None]<lengths[:,None]):
            raise ValueError('nonempty right-contiguous insert mask required')
        positions = torch.arange(600,device=x.device)[None].expand(b,-1)
        left_length = (600-lengths)//2
        insert_pos = positions-left_length[:,None]
        take_insert = (insert_pos>=0)&(insert_pos<lengths[:,None])
        insert = x.masked_fill(~valid[:,None],0).gather(2,insert_pos.clamp(0,width-1)[:,None].expand(-1,5,-1))
        left = self.left[None].expand(b,-1,-1).gather(2,
            (positions+300-left_length[:,None]).clamp(0,299)[:,None].expand(-1,5,-1))
        right = self.right[None].expand(b,-1,-1).gather(2,
            (insert_pos-lengths[:,None]).clamp(0,299)[:,None].expand(-1,5,-1))
        dna = torch.where((insert_pos<0)[:,None],left,torch.where(take_insert[:,None],insert,right))
        return torch.cat([dna,take_insert[:,None].to(x.dtype)],1)

    @staticmethod
    def reverse_construct(full):
        if full.ndim!=3 or full.shape[1:]!=(6,600):
            raise ValueError('six-channel 600bp constructs required')
        return full[:,[3,2,1,0,4,5]].flip(-1)

    def forward_construct(self,full):
        features = self.project(self.pool(self.stages(self.stem(full))))
        return torch.cat([head(features) for head in self.heads],1)

    def forward(self,x,pad_mask=None):
        full = self.construct(x,pad_mask)
        rc = self.reverse_construct(full)
        if self.training:
            choose = torch.rand(len(x),1,1,device=x.device)<.5
            return self.forward_construct(torch.where(choose,rc,full))
        return (self.forward_construct(full)+self.forward_construct(rc))*.5
