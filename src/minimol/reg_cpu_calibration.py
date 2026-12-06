"""CPU-only calibration derivative of an already selected immutable Reg bundle.

Weights stay fixed. Only inner calibration fits temperature; development is a
reported check, not a selection rule. No official test data or predictions read.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_decide import calibrate_temperature
from minimol.models.tiny_screen import event_probability
from minimol.reg_evidence_package import read, sha, verify_package
from minimol.reg_tiny_runtime import TinyRegManifest, TinyRegPredictor
from minimol.training.reg_array_data import load_cache
from minimol.training.reg_array_train import predict


def brier(mu, scale, y, mask, thresholds, temperature):
    probability = event_probability(mu, mu.new_tensor(thresholds), scale, temperature)
    target = (y.unsqueeze(-1) > y.new_tensor(thresholds)).to(probability.dtype)
    selected = mask.unsqueeze(-1).expand_as(probability)
    errors = ((probability-target).square()*selected).sum((1, 2))/selected.sum((1, 2)).clamp(min=1)
    keep = mask.any(-1)
    if not bool(keep.any()) or not bool(torch.isfinite(errors[keep]).all()):
        raise ValueError('finite valid development targets required')
    return float(errors[keep].mean())


def calibrate_cpu_bundle(package, cache, out, *, seed=11):
    started = time.monotonic()
    package, cache, out = map(Path, [package, cache, out])
    if out.exists():
        raise ValueError('CPU derivative already exists; do not overwrite')
    info = verify_package(package)
    protocol = read(package/'evidence/protocol.json')
    if seed != protocol['seeds'][0]:
        raise ValueError('this deployment check uses the predeclared default seed only')
    parent = package/'models'/f'seed{seed}'
    model = TinyRegPredictor.load(parent, device='cpu')
    if model.manifest.recipe != info['selected_recipe'] or model.manifest.constant_scale is not None:
        raise ValueError('selected learned-scale recipe required')
    stage = Path(protocol['source_stage'])
    _, journal = verify_receipts(stage)
    if journal['status'] != 'completed':
        raise ValueError('completed original producer required')
    source_model = next(m for m in protocol['models'] if m['seed'] == seed and m['recipe'] == info['selected_recipe'])
    report = read(Path(source_model['run'])/'metrics.json')
    if (report['checkpoint_sha256'] != model.manifest.source_checkpoint_sha256
            or report['source_hashes'].get('array_manifest') != sha(cache/'manifest.json')):
        raise ValueError('CPU calibration cache/checkpoint differs from original provenance')
    cache_manifest, arrays = load_cache(cache)
    if (cache_manifest['data_sha256'] != model.manifest.data_sha256
            or cache_manifest['official_test_used'] is not False
            or set(arrays) != {'train', 'validation', 'calibration'}):
        raise ValueError('only original official-train inner partitions allowed')
    scaler = LabelScaler().fit(arrays['train']['y'], arrays['train']['mask'])
    cmu, cscale, cy, cmask = predict(model.model, arrays['calibration'], scaler, torch.device('cpu'), 128)
    # The fixed fitter sees calibration tensors only. No development-based choice.
    temperature = calibrate_temperature(cmu, cscale, cy, cmask)
    mu, scale, y, mask = predict(model.model, arrays['validation'], scaler, torch.device('cpu'), 128)
    thresholds = model.manifest.calibration_thresholds
    before = brier(mu, scale, y, mask, thresholds, model.manifest.temperature)
    after = brier(mu, scale, y, mask, thresholds, temperature)
    calibration = {'format': 'reg_cpu_calibration_v1', 'seed': seed, 'recipe': info['selected_recipe'],
        'fit_split': 'inner_calibration', 'development_used_for_fit_or_selection': False,
        'test_labels_opened': False, 'official_test_reused': False, 'weights_changed': False,
        'parent_model_id': model.model_id, 'parent_package_sha256': sha(package/'package.json'),
        'source_checkpoint_sha256': model.manifest.source_checkpoint_sha256,
        'cache_manifest_sha256': sha(cache/'manifest.json'),
        'old_gpu_temperature': model.manifest.temperature, 'cpu_temperature': temperature,
        'calibration_objects': len(cy), 'development_objects': len(y),
        'cpu_development_brier_old_map': before, 'cpu_development_brier_refitted_map': after,
        'device_type': 'cpu', 'dtype': 'float32', 'batch_size': 128, 'cpu_threads': torch.get_num_threads(),
        'fitter_steps': 120, 'elapsed_seconds': time.monotonic()-started,
        'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE',
        'scope': 'CPU calibration/development deployment check. Recorded CUDA family test evidence is not transferred to this recalibrated derivative.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.'+out.name+'.', dir=out.parent))
    try:
        shutil.copy2(parent/'model.safetensors', temporary/'model.safetensors')
        values = model.manifest.model_dump()
        values.update(temperature=temperature, calibration_device_type='cpu')
        metadata = TinyRegManifest.model_validate(values)
        (temporary/'manifest.json').write_text(metadata.model_dump_json(indent=2)+'\n')
        (temporary/'calibration.json').write_text(json.dumps(calibration, indent=2)+'\n')
        (temporary/'MODEL_CARD.md').write_text(
            '# Reg CPU calibration derivative\n\nFixed weights from default predeclared seed. '
            'Temperature refit on original inner calibration only; development is reported without selecting a map. '
            'No test labels/predictions accessed. This derivative has no independent CPU holdout claim. '
            'Research development only; LOCAL_USE; release NOT_READY. '
            'Use the recorded thread count and batch128 for numeric reproduction.\n')
        reloaded = TinyRegPredictor.load(temporary, device='cpu')
        if sha(temporary/'model.safetensors') != model.manifest.weights_sha256:
            raise ValueError('CPU calibration unexpectedly changed weights')
        temporary.rename(out)
        return {**calibration, 'bundle': str(out), 'model_id': reloaded.model_id}
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
