"""Local fixed-weight ensemble inference without training tables or test labels."""
import json
from pathlib import Path

import torch

from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.models.own_reg_ensemble import OwnRegEnsemble
from minimol.models.reg_expanded import ExpandedReg
from minimol.tracking import sha256_file
from minimol.training.reg_readout_probe import ResidualReadout

CELLS = ['K562','HepG2','SK-N-SH']


def encode_sequences(sequences):
    if not sequences:
        raise ValueError('at least one DNA sequence required')
    x = torch.zeros(len(sequences),5,200)
    mask = torch.zeros(len(sequences),200,dtype=torch.bool)
    symbols = {base:i for i,base in enumerate('ACGTN')}
    for index,text in enumerate(sequences):
        if not isinstance(text,str):
            raise ValueError('DNA must be a string')
        dna = text.strip().upper()
        if not 1<=len(dna)<=200 or set(dna)-set(symbols):
            raise ValueError('DNA must contain1–200ACGTN bases; no truncation')
        mask[index,:len(dna)] = True
        x[index,[symbols[c] for c in dna],torch.arange(len(dna))] = 1.
    return x,mask


def _checkpoint_flanks(state):
    result = []
    for key in ['left','right']:
        value = state[key].cpu()
        if (value.shape!=(5,300) or not bool(((value==0)|(value==1)).all()) or
                not bool((value[:4].sum(0)==1).all()) or bool(value[4].any())):
            raise ValueError('checkpoint must contain two exact300bpACGT reporter flanks')
        result.append(''.join('ACGT'[i] for i in value[:4].argmax(0).tolist()))
    return result


def load_ensemble(manifest_path,device='cpu'):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest['schema']!='minimol_reg_ensemble_research_v1' or manifest['blend']!=[.5,.5]:
        raise ValueError('unsupported model manifest or ensemble weights')
    if str(device) not in {'cpu','cuda:0'}:
        raise ValueError('only CPU or GPU0 supported')
    blobs = {}
    for name,info in manifest['components'].items():
        path = (manifest_path.parent/info['path']).resolve()
        if sha256_file(path)!=info['sha256']:
            raise ValueError('checkpoint SHA256 mismatch: '+name)
        # Only the explicitly pinned, locally produced research checkpoints are loaded.
        blobs[name] = torch.load(path,map_location='cpu',weights_only=False)
        if blobs[name]['metadata'].get('test_labels_used') is not False:
            raise ValueError('checkpoint metadata must exclude test-label training')
    construct = ConstructRegV2(flanks=_checkpoint_flanks(blobs['construct']['model_state']))
    construct.load_state_dict(blobs['construct']['model_state'])
    expanded = ResidualReadout(ExpandedReg(),'summary')
    expanded.load_state_dict(blobs['expanded']['model_state'])
    model = OwnRegEnsemble(construct,expanded).to(torch.device(device)).eval()
    if model.parameter_count!=manifest['parameters']:
        raise ValueError('manifest parameter count mismatch')
    return model,manifest


@torch.inference_mode()
def predict_sequences(model,sequences,batch_size=128):
    if model.training:
        raise ValueError('prediction requires eval mode')
    if not isinstance(batch_size,int) or isinstance(batch_size,bool) or batch_size<1:
        raise ValueError('positive integer batch size required')
    device = next(model.parameters()).device
    predictions = []
    for start in range(0,len(sequences),batch_size):
        x,mask = encode_sequences(sequences[start:start+batch_size])
        full = bool(mask.all())
        mu = model(x.to(device),None if full else mask.to(device))
        if mu.shape!=(len(x),3) or not bool(torch.isfinite(mu).all()):
            raise ValueError('invalid ensemble output')
        predictions.extend(mu.float().cpu().tolist())
    return predictions
