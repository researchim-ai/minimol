"""Portable Solv-Context inference: solute, solvent, temperature to log10 mole fraction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from minimol import research_solv_context as base
from minimol.hub.core import read_json
from minimol.research_solv_context_regularized import RegularizedContext
from minimol.runtime import code_file
from minimol.tracking import sha256_file


def encode(rows, state):
    if not isinstance(rows, list) or not rows:
        raise ValueError('nonempty list of records required')
    cleaned = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'solute_smiles', 'solvent_smiles', 'temperature_K'}:
            raise ValueError('exactly solute_smiles, solvent_smiles, temperature_K required')
        pair = []
        for key in ['solute_smiles', 'solvent_smiles']:
            value = row[key]
            mol = Chem.MolFromSmiles(value) if isinstance(value, str) and value.strip() else None
            if mol is None or not 1 <= mol.GetNumAtoms() <= 256:
                raise ValueError('whole SMILES with 1..256 atoms required')
            pair.append(Chem.MolToSmiles(mol, isomericSmiles=True))
        t = row['temperature_K']
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t) or not 200 <= t <= 500:
            raise ValueError('temperature_K must be finite in [200,500]')
        cleaned.append((*pair, float(t)))
    smiles = sorted({s for row in cleaned for s in row[:2]})
    lookup = {s: i for i, s in enumerate(smiles)}
    x = base.molecule_features(smiles)
    x[:, 1024:] = np.clip((x[:, 1024:] - np.array(state['descriptor_mean'], np.float32)) /
                          np.array(state['descriptor_scale'], np.float32), -10, 10)
    t = np.array([r[2] for r in cleaned], np.float32)
    return x, dict(solute=np.array([lookup[r[0]] for r in cleaned]),
                   solvent=np.array([lookup[r[1]] for r in cleaned]),
                   temperature=np.column_stack([(t-300)/50, 10*(300/t-1)]).astype(np.float32))


def predict(bundle, rows, ensemble=False):
    root = Path(bundle).resolve()
    c = read_json(root/'manifest.json')
    if c['schema'] != 'minimol_solv_context_bundle_v1':
        raise ValueError('context bundle required')
    for name, digest in c['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != digest:
            raise ValueError('bundle integrity mismatch')
    for name, digest in c['code_pins'].items():
        if sha256_file(code_file(name)) != digest:
            raise ValueError('runtime code changed')
    state = read_json(root/'normalization.json')
    x, part = encode(rows, state)
    x, parts = base.tensors(x, {'query': part}, 'cpu')
    values = []
    for seed in ([11, 29, 47] if ensemble else [11]):
        model = RegularizedContext()
        model.load_state_dict(torch.load(root/f'seed{seed}.pt', map_location='cpu', weights_only=True))
        values.append(base.predict(model, x, parts['query'], state))
    y = np.mean(values, axis=0)
    return [dict(log10_mole_fraction=float(v), mole_fraction=float(10.**v)) for v in y]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle')
    parser.add_argument('records', help='JSON list with only solute_smiles, solvent_smiles, temperature_K')
    parser.add_argument('--ensemble', action='store_true')
    args = parser.parse_args(argv)
    print(json.dumps(predict(args.bundle, read_json(args.records), args.ensemble), indent=2))


if __name__ == '__main__':
    main()
