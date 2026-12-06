#!/usr/bin/env python3
"""Fork a complete epoch-boundary checkpoint bundle without modifying its parent."""
import argparse
import shutil
from pathlib import Path

import torch

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def clone_bundle(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError('destination already exists; refusing overwrite')
    names = ['checkpoint_last.pt', 'checkpoint_best.pt']
    hashes = {name: sha256_file(source/name) for name in names}
    blob = torch.load(source/'checkpoint_last.pt', map_location='cpu', weights_only=False)
    state = blob['training_state']
    if not state['epoch_complete'] or not blob.get('rng_state'):
        raise ValueError('complete epoch/RNG state required')
    destination.mkdir(parents=True)
    for name in names:
        shutil.copy2(source/name, destination/name)
        if sha256_file(destination/name) != hashes[name] or sha256_file(source/name) != hashes[name]:
            raise ValueError('checkpoint copy identity failed')
    report = {'source': str(source), 'destination': str(destination), 'checkpoint_sha256': hashes,
        'next_epoch': state['next_epoch'], 'optimizer_updates': state['step'],
        'declared_horizon': state['plan']['epochs'], 'optimizer_reset': False, 'parent_modified': False}
    atomic_json(destination.parent/'clone_receipt.json', report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--destination', required=True)
    a = p.parse_args()
    print(clone_bundle(a.source, a.destination))
