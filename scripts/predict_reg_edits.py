#!/usr/bin/env python3
"""Rank unmeasured single-base edits; outputs are model estimates, not measurements."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimol.models.reg_edit import EditRegressor
from minimol.training.reg_edit_engine import encode


def predict_edits_checkpoint(checkpoint, sequence, context, *, limit=20, device='cpu'):
    sequence = sequence.upper()
    if limit < 1 or not 4 <= len(sequence) <= 1000 or set(sequence)-set('ACGTN'):
        raise ValueError('4..1000 DNA bases and a positive output limit required')
    blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = blob['metadata']
    if meta.get('model_family') != 'edit_reg_v1' or context not in meta['contexts']:
        raise ValueError('compatible checkpoint and supported measured context required')
    model = EditRegressor(meta['contexts'], meta['activity_contexts'], meta['mode']).to(device).eval()
    model.load_state_dict(blob['model_state'], strict=True)
    c = meta['contexts'].index(context)
    positions = [p for p, base in enumerate(sequence) if base != 'N' for alt in 'ACGT' if alt != base]
    alternatives = [a for base in sequence if base != 'N' for a, alt in enumerate('ACGT') if alt != base]
    if not positions:
        raise ValueError('at least one known reference base required')
    with torch.no_grad():
        mu, sigma = model.effects(encode(sequence).to(device), torch.tensor([c], device=device),
            torch.tensor(positions, device=device), torch.tensor(alternatives, device=device))
    scale = meta['effect_scales'][c]
    mu, sigma = mu.cpu().numpy()*scale, sigma.cpu().numpy()*scale
    ids = np.argsort(-mu, kind='stable')[:limit]
    return {'context': context, 'model_parameters': model.parameter_count,
        'candidates_scored': len(mu), 'label_kind': 'unmeasured_model_estimate',
        'uncertainty': 'uncalibrated learned residual scale; not a confidence guarantee',
        'scope': 'single SNVs in genomic-forward context; combined edits require new scoring',
        'candidates': [{'position_zero_based': positions[i], 'ref': sequence[positions[i]],
            'alt': 'ACGT'[alternatives[i]], 'predicted_coefficient': float(mu[i]),
            'residual_scale': float(sigma[i])} for i in ids]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--sequence', required=True)
    p.add_argument('--context', required=True)
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise ValueError('output exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(predict_edits_checkpoint(a.checkpoint, a.sequence, a.context, limit=a.limit), indent=2)+'\n')


if __name__ == '__main__':
    main()
