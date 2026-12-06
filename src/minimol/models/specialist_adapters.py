"""Load pinned authors' networks from ignored artifacts, preserving their forward code."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import math
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

SOURCE = Path('artifacts/specialist_sources_v1')


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def malinois_model():
    root = SOURCE/'boda2/boda'
    layers = load_file('minimol_boda_layers', root/'model/custom_layers.py')
    # Only the unused CLI parser in losses depends on common.utils.
    tree = ast.parse((root/'model/loss_functions.py').read_text())
    tree.body = [n for n in tree.body if not isinstance(n, ast.ImportFrom) or n.level == 0]
    losses = {'utils': SimpleNamespace(str2bool=bool)}
    exec(compile(tree, str(root/'model/loss_functions.py'), 'exec'), losses)
    tree = ast.parse((root/'model/basset.py').read_text())
    tree.body = [n for n in tree.body if (isinstance(n, ast.ClassDef) and n.name == 'BassetBranched')
                 or (isinstance(n, ast.FunctionDef) and n.name == 'get_padding')]
    namespace = {'nn': nn, 'torch': torch, 'math': math, 'argparse': argparse,
        'OrderedDict': OrderedDict, 'ptl': SimpleNamespace(LightningModule=nn.Module),
        'loss_functions': SimpleNamespace(**losses),
        **{k: getattr(layers, k) for k in ['Conv1dNorm', 'LinearNorm', 'GroupedLinear', 'RepeatLayer', 'BranchedLinear']}}
    exec(compile(tree, str(root/'model/basset.py'), 'exec'), namespace)
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(SOURCE/'malinois_checkpoint.pt', map_location='cpu', weights_only=True)
    model = namespace['BassetBranched'](**vars(checkpoint['model_hparams']))
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    constants = load_file('minimol_boda_constants', root/'common/constants.py')
    return model, constants, checkpoint


def encode_flank(text):
    return torch.tensor([[float(base == nucleotide) for base in text] for nucleotide in 'ACGT'])


class HumanLegNet(nn.Module):
    """Official HumanLegNet backbone with an explicitly adapted three-output head."""

    def __init__(self, recipe='human_legnet', n_assays=3):
        super().__init__()
        official = load_file('minimol_official_human_legnet', SOURCE/'human_legnet/model.py')
        self.network = official.LegNet(in_ch=4, stem_ch=64, stem_ks=11, ef_ks=9,
            ef_block_sizes=[80, 96, 112, 128], pool_sizes=[2, 2, 2, 2], resize_factor=4)
        self.network.head[-1] = nn.Linear(256, n_assays)
        self.register_buffer('left', encode_flank('GGCCCGCTCTAGACCTGCAGG')[None])
        self.register_buffer('right', encode_flank('CACTAGAGG')[None])
        self.recipe = recipe

    def forward(self, x, pad_mask=None):
        if x.shape[-1] > 200:
            raise ValueError('HumanLegNet adaptation accepts at most200bp; never truncate')
        length = x.shape[-1]
        valid_lengths = (pad_mask.sum(-1) if pad_mask is not None else
                         torch.full((len(x),), length, device=x.device, dtype=torch.long))
        insert = x[:, :4]
        indices = (valid_lengths[:, None]-1-torch.arange(length, device=x.device)[None]).clamp(min=0)
        rc = insert.flip(1).gather(2, indices[:, None].expand(-1, 4, -1))
        rc = rc*(torch.arange(length, device=x.device)[None] < valid_lengths[:, None])[:, None]

        def assemble(v):
            v = F.pad(v, (0, 200-length))
            return torch.cat([self.left.expand(len(v), -1, -1), v, self.right.expand(len(v), -1, -1)], -1)

        if self.training:
            reverse = torch.rand(len(x), 1, 1, device=x.device) < .5
            return self.network(assemble(torch.where(reverse, rc, insert)))
        return (self.network(assemble(insert))+self.network(assemble(rc)))/2
