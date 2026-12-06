"""Fresh 25/50nt RNA architectures;no old-state loading or unused100nt head columns."""

import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from minimol.hub.core import cache_destination, write_json
from minimol.research_rna_grouped import MaskedGroupNorm

FAMILIES=['gated37k','reference475k']


def encode(sequences):
    sequences=list(sequences)
    if not sequences or any(not isinstance(s,str) or len(s) not in {25,50} or set(s)-set('ACGT') for s in sequences):
        raise ValueError('exact directional25/50nt ACGT required')
    x=np.zeros((len(sequences),4,50),np.float32)
    mask=np.zeros((len(sequences),1,50),bool)
    alphabet={b:i for i,b in enumerate('ACGT')}
    for i,s in enumerate(sequences):
        start=50-len(s)
        x[i,[alphabet[b] for b in s],np.arange(start,50)]=1
        mask[i,0,start:]=True
    return x,mask


def masked(x,mask):
    if x.ndim!=3 or x.shape[1:]!=(4,50) or mask.shape!=(len(x),1,50) or mask.dtype!=torch.bool:
        raise ValueError('batch4x50 and bool batch1x50 mask required')
    # Dataset/API encoder validates contiguous nonempty masks once onCPU.
    # No per-forward GPU-to-CPU scalar checks in the training hot path.
    return x.masked_fill(~mask,0)


class Gated37k(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(4,32,7,padding=3),MaskedGroupNorm(),nn.SiLU())
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv1d(32,32,5,padding=2*d,dilation=d),MaskedGroupNorm(),nn.SiLU()) for d in [2,4]])
        self.gates=nn.Parameter(torch.zeros(2,32))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(1600,16),nn.LayerNorm(16),nn.SiLU(),nn.Dropout(.1),nn.Linear(16,1))

    def forward(self,x,mask):
        x=masked(x,mask)
        x=F.silu(self.stem[1](self.stem[0](x),mask))
        for gate,branch in zip(self.gates,self.branches,strict=True):
            b=F.silu(branch[1](branch[0](x),mask))
            x=(x+torch.sigmoid(gate)[None,:,None]*b).masked_fill(~mask,0)
        return self.head(x).squeeze(1)


class Reference475k(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs=nn.ModuleList([nn.Conv1d(4,120,8),nn.Conv1d(120,120,8),nn.Conv1d(120,120,8)])
        self.head=nn.Sequential(nn.Linear(6000,40),nn.ReLU(),nn.Dropout(.2),nn.Linear(40,1))

    def forward(self,x,mask):
        x=masked(x,mask)
        for conv in self.convs:
            x=F.relu(conv(F.pad(x,(3,4)))).masked_fill(~mask,0)
        return self.head(x.transpose(1,2).reshape(len(x),6000)).squeeze(1)


def build(family,seed):
    if family not in FAMILIES:
        raise ValueError('two fresh architecture families required')
    torch.manual_seed(seed)
    model=Gated37k() if family=='gated37k' else Reference475k()
    for layer in model.modules():
        if isinstance(layer,(nn.Linear,nn.Conv1d)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def setup(device):
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.35,0)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)


def profile(out):
    setup('cuda:0')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    rows=[]
    for family in FAMILIES:
        for batch in [1024,2048]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model=build(family,11).to('cuda:0')
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            x=torch.zeros(batch,4,50,device='cuda:0')
            mask=torch.ones(batch,1,50,dtype=torch.bool,device='cuda:0')
            mask[:batch//2,:,:25]=False
            x[:,0,:]=1
            y=torch.zeros(batch,device='cuda:0')
            for i in range(11):
                if i==3:
                    torch.cuda.synchronize()
                    start=time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.mse_loss(model(x,mask),y)
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            seconds=time.monotonic()-start
            rows.append(dict(family=family,batch=batch,examples_per_second=8*batch/seconds,
                seconds_per_step=seconds/8,peak_allocated_bytes=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in model.parameters())))
            del model,optimizer,x,mask,y
    by={(r['family'],r['batch']):r for r in rows}
    chosen=2048 if all(by[(f,2048)]['examples_per_second']>=1.1*by[(f,1024)]['examples_per_second'] for f in FAMILIES) else 1024
    result=dict(schema='minimol_rna_castillo_synthetic_profile_v1',status='SYNTHETIC_TRAINING_PROFILE_COMPLETE',rows=rows,chosen_batch=chosen,
        rule='2048onlyif>=10%throughputgainforBOTHfamilies,otherwise1024',study_data_or_targets_read=False,
        synthetic_models_discarded=True,precision='float32,TF32off,deterministicalgorithms',gpu='cuda:0',memory_fraction=.35)
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    profile(args.out)


if __name__=='__main__':
    main()
