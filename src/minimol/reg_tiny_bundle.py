"""Export verified completed Reg runs to local safetensors research bundles."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_confirmation import read_reg_result
from minimol.models.blocks import count_parameters
from minimol.models.tiny_screen import TinyScreen
from minimol.reg_tiny_runtime import TinyRegManifest, TinyRegPredictor, architecture_hashes, digest


def export_tiny_reg(stage, run, cache, out):
    from safetensors.torch import save_file

    stage, run, cache, out = map(Path, [stage, run, cache, out])
    if out.exists():
        raise ValueError('research bundle already exists; do not overwrite')
    plan, status = verify_receipts(stage)
    result = read_reg_result(run)
    report = result['report']
    recipe, seed = report['recipe'], report['seed']
    job_name = f'seed{seed}_{recipe}'
    if job_name not in status['completed']:
        raise ValueError('completed producer receipt required for this run')
    job = next(j for j in plan.jobs if j.name == job_name)
    if '--out' not in job.argv or Path(job.argv[job.argv.index('--out')+1]).resolve() != run.resolve():
        raise ValueError('producer receipt belongs to another run')
    checkpoint = run/'checkpoint_best.pt'
    # Trusted local training checkpoint, already bound to verified report/receipt.
    blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
    metadata = blob['metadata']
    for key in ['data_sha256', 'source_hashes', 'seed', 'recipe', 'param_count']:
        if metadata.get(key) != report.get(key):
            raise ValueError('checkpoint/report identity differs: '+key)
    if metadata.get('task') != 'tiny_screen' or metadata.get('padding_policy') != 'mask_aware':
        raise ValueError('only mask-aware TinyScreen raw-log2FC checkpoints are supported')
    device_type = blob['training_state']['plan']['device_type']
    cache_path = cache/'manifest.json'
    cache_manifest = json.loads(cache_path.read_text())
    if (report['source_hashes'].get('array_manifest') != digest(cache_path)
            or cache_manifest['data_sha256'] != report['data_sha256']):
        raise ValueError('training cache differs from checkpoint provenance')
    length_path = cache/'train/lengths.npy'
    if digest(length_path) != cache_manifest['array_hashes']['train/lengths.npy']:
        raise ValueError('training length array changed')
    lengths = np.load(length_path, allow_pickle=False, mmap_mode='r')
    assays = metadata['assay_names']
    if list(report['per_assay']) != assays or cache_manifest['assays'] != assays:
        raise ValueError('assay ordering differs')
    hashes = architecture_hashes()
    for name, key in {'tiny_screen.py': 'models/tiny_screen.py', 'blocks.py': 'models/blocks.py',
                      'sequences.py': 'data/sequences.py'}.items():
        if report['source_hashes'].get(key) != hashes[name]:
            raise ValueError('model/sequence implementation changed since training')
    model = TinyScreen(recipe, n_assays=len(assays))
    model.load_state_dict(blob['model_state'], strict=True)
    constant_scale = None
    if recipe == 'huber':
        with np.load(run/'development_predictions.npz', allow_pickle=False) as saved:
            values = saved['scale']
            if not np.array_equal(values, np.broadcast_to(values[:1], values.shape)):
                raise ValueError('Huber calibration scale must be constant per assay')
            constant_scale = values[0].tolist()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.'+out.name+'.', dir=out.parent))
    try:
        weights = temporary/'model.safetensors'
        tensors = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        if any(not bool(torch.isfinite(v).all()) for v in tensors.values()):
            raise ValueError('nonfinite checkpoint weights')
        save_file(tensors, str(weights))
        if digest(checkpoint) != report['checkpoint_sha256']:
            raise ValueError('source checkpoint changed during export')
        manifest = TinyRegManifest(recipe=recipe, assays=assays, seed=seed,
            param_count=count_parameters(model), weights_sha256=digest(weights),
            data_sha256=report['data_sha256'], source_checkpoint_sha256=digest(checkpoint),
            architecture_hashes=hashes, temperature=report['temperature'], constant_scale=constant_scale,
            calibration_thresholds=report['held_out_thresholds'],
            training_length_min=int(lengths.min()), training_length_max=int(lengths.max()),
            calibration_device_type=device_type)
        (temporary/'manifest.json').write_text(manifest.model_dump_json(indent=2)+'\n')
        # Verify the portable format can actually reload before committing export.
        reloaded = TinyRegPredictor.load(temporary)
        (temporary/'MODEL_CARD.md').write_text(
            '# Minimol Reg Tiny — local research bundle\n\n'
            f'Recipe: {recipe}; seed: {seed}; measured parameters: {manifest.param_count}.\n\n'
            'Input: DNA. Outputs: raw log2FC locations and logistic exceedance probabilities.\n'
            'Assays: '+', '.join(assays)+'.\n\n'
            'Evidence: completed development run, not independent confirmation. '
            'Release: NOT_READY. Data-derived weights: LOCAL_USE; no redistribution grant.\n\n'
            'The frozen temperature/scale map is reused without fitting on prediction inputs. '
            'Device-type matching is reported; cross-device calibration validation is not implied.\n\n'
            f'Model identity: {reloaded.model_id}.\n')
        temporary.rename(out)
        return {'bundle': str(out), 'model_id': reloaded.model_id,
                'param_count': manifest.param_count, 'evidence_status': manifest.evidence_status,
                'release_decision': 'NOT_READY'}
    except BaseException:
        shutil.rmtree(temporary)
        raise
