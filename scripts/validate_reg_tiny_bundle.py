#!/usr/bin/env python3
"""Check portable inference against saved development outputs, without any refit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minimol.data.sequences import one_hot_sequence, sequence_hash
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.models.tiny_screen import TinyScreen, event_probability
from minimol.reg_tiny_runtime import TinyRegPredictor, digest
from minimol.training.decision_workflow import atomic_json
from minimol.training.reg_array_data import load_cache

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle', required=True)
p.add_argument('--run', required=True)
p.add_argument('--cache', required=True)
p.add_argument('--out', required=True)
p.add_argument('--device', default='cpu')
p.add_argument('--samples', type=int, default=128)
p.add_argument('--reference-mode', choices=['saved_development', 'checkpoint_cpu'], default='saved_development')
a = p.parse_args()
if not 1 <= a.samples <= 128 or Path(a.out).exists():
    raise ValueError('new report and sample count1..128 required')
model = TinyRegPredictor.load(a.bundle, device=a.device)
reference = read_reg_result(a.run)['report']
manifest, partitions = load_cache(a.cache)
if (model.manifest.source_checkpoint_sha256 != reference['checkpoint_sha256']
        or model.manifest.data_sha256 != manifest['data_sha256']
        or reference['source_hashes']['array_manifest'] != digest(Path(a.cache)/'manifest.json')):
    raise ValueError('bundle/reference/cache identities differ')
arrays = partitions['validation']
count = min(a.samples, len(arrays['y']))
alphabet = np.array(list('ACGTN'))
candidates = []
for index in range(count):
    length = int(arrays['lengths'][index])
    sequence = ''.join(alphabet[arrays['codes'][index, :length]])
    if sequence_hash(sequence) != arrays['sequence_hash'][index]:
        raise ValueError('reconstructed validation DNA differs from its hash')
    candidates.append({'id': str(arrays['sequence_hash'][index]), 'sequence': sequence})
thresholds = reference['held_out_thresholds']
result = model.predict(candidates, thresholds=thresholds)
with np.load(Path(a.run)/'development_predictions.npz', allow_pickle=False) as saved:
    if not np.array_equal(saved['sequence_hash'][:count], arrays['sequence_hash'][:count]):
        raise ValueError('reference and cache ordering differ')
    mu, scale = saved['mu'][:count], saved['scale'][:count]
if a.reference_mode == 'checkpoint_cpu':
    if model.device.type != 'cpu':
        raise ValueError('checkpoint_cpu reference requires CPU inference')
    reference_model = TinyScreen(reference['recipe'], n_assays=len(model.manifest.assays)).eval()
    blob = torch.load(Path(a.run)/'checkpoint_best.pt', map_location='cpu', weights_only=False)
    reference_model.load_state_dict(blob['model_state'], strict=True)
    width = max(len(c['sequence']) for c in candidates)
    encoded, masks = [], []
    for candidate in candidates:
        text = candidate['sequence']
        x = one_hot_sequence(text)
        padding = torch.zeros(5, width-len(text))
        padding[4] = 1.
        encoded.append(torch.cat([x, padding], dim=-1))
        masks.append(torch.arange(width) < len(text))
    with torch.no_grad():
        output = reference_model(torch.stack(encoded), torch.stack(masks))
        ref_mu, ref_scale = output if isinstance(output, tuple) else (
            output, output.new_tensor(model.manifest.constant_scale).reshape(1, -1).expand_as(output))
    mu, scale = ref_mu.numpy(), ref_scale.numpy()
expected_p = event_probability(torch.from_numpy(mu), torch.tensor(thresholds),
    torch.from_numpy(scale), reference['temperature']).numpy()
actual_mu = np.asarray([[r['assays'][name]['location_log2fc'] for name in model.manifest.assays]
                        for r in result['predictions']])
actual_p = np.asarray([[r['assays'][name]['probability_above'] for name in model.manifest.assays]
                       for r in result['predictions']])
mu_error = float(np.abs(actual_mu-mu).max())
p_error = float(np.abs(actual_p-expected_p).max())
passed = mu_error <= 1e-4 and p_error <= 1e-4
report = {'status': 'PASS' if passed else 'NO_GO', 'model_id': model.model_id,
    'samples': count, 'device_type': model.device.type, 'max_location_error': mu_error,
    'max_probability_error': p_error, 'absolute_tolerance': 1e-4,
    'source_checkpoint_sha256': reference['checkpoint_sha256'], 'test_labels_opened': False,
    'reference_mode': a.reference_mode,
    'calibration_device_type_matches': result['calibration_device_type_matches'],
    'calibration_refit': False, 'release_decision': 'NOT_READY',
    'scope': 'Deterministic prefix development sample numeric parity; not full calibration validation or independent model quality.'}
atomic_json(a.out, report)
print(json.dumps(report, indent=2))
if not passed:
    raise ValueError('bundle inference differs from saved development outputs')
