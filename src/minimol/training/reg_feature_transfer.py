"""Train-only Basset feature transfer into the unchanged compact GatedReg encoder."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.reg_author_transfer import AuthorTransferReg
from minimol.models.reg_gated import GatedReg
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import amp_context, fit, move_batch, resolve_device
from minimol.training.reg_array_train import forward_batch, make_loader
from minimol.training.reg_length_train import grouped_loader


class BassetFeatureTeacher(nn.Module):
    """Frozen shared parent features; no MPRA-trained or random task head is used."""

    def __init__(self):
        super().__init__()
        self.backbone = AuthorTransferReg()
        # Only conv1..3/linear1 are evaluated, all restored from the raw parent.
        del self.backbone.network.branched
        del self.backbone.network.output
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x, pad_mask=None):
        construct = self.backbone.construct(x, pad_mask)
        network = self.backbone.network

        def features(v):
            return network.nonlin(network.linear1(network.encode(v)))

        return (features(construct) + features(construct.flip([1, 2]))) / 2


class FeatureStudent(nn.Module):
    """Temporary projection is discarded; deployment still uses 915375 parameters."""

    def __init__(self, feature_width=1000):
        super().__init__()
        self.encoder = GatedReg().encoder
        self.projection = nn.Linear(144, feature_width)

    def forward(self, x, pad_mask=None):
        return self.projection(self.encoder(x, pad_mask))


def load_encoder_initialization(model, path):
    blob = torch.load(path, map_location='cpu', weights_only=True)
    if blob.get('format') != 'gated_basset_features_v1':
        raise ValueError('unsupported encoder initialization')
    if blob['metadata'].get('training_partition') != 'train':
        raise ValueError('feature transfer must use train only')
    model.encoder.load_state_dict(blob['encoder_state'], strict=True)
    return blob['metadata']


def pretrain_encoder(train_arrays, out, *, provenance, epochs=2, seed=11,
                     batch_size=128, stats_count=4096, max_steps=None):
    """No validation/calibration arrays are accepted; MPRA labels never enter loss."""
    if epochs < 1 or stats_count < 2:
        raise ValueError('positive epoch budget and at least two statistics rows required')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'encoder.pt').exists():
        raise ValueError('completed feature initialization cannot be overwritten')
    started = time.monotonic()
    set_seed(seed)
    device = resolve_device()
    student = FeatureStudent().to(device)
    teacher = BassetFeatureTeacher().to(device)
    scaler = LabelScaler().fit(train_arrays['y'], train_arrays['mask'])
    ids = np.argsort(train_arrays['sequence_hash'], kind='stable')[:stats_count]
    if len(ids) < 2:
        raise ValueError('insufficient train sequences')
    probe = {k: v[ids] for k, v in train_arrays.items()}
    probe_loader = make_loader(probe, scaler, batch_size=batch_size)
    targets = []
    for batch in probe_loader:
        batch = move_batch(batch, device)
        with amp_context(device, 'bf16'):
            targets.append(forward_batch(teacher, batch).float().cpu())
    targets = torch.cat(targets)
    if not torch.isfinite(targets).all():
        raise ValueError('nonfinite teacher features')
    mean = targets.mean(0).to(device)
    std = targets.std(0, unbiased=False).clamp_min(.05).to(device)
    train_loader = grouped_loader(train_arrays, scaler, batch_size=batch_size,
                                  shuffle=True, seed=seed)

    def loss_fn(module, batch):
        with torch.no_grad():
            target = (forward_batch(teacher, batch).float() - mean) / std
        return (forward_batch(module, batch).float() - target).square().mean()

    def probe_loss(module):
        module.eval()
        total, count = 0., 0
        with torch.no_grad(), amp_context(device, 'bf16'):
            for batch in probe_loader:
                batch = move_batch(batch, device)
                n = len(batch['x'])
                total += float(loss_fn(module, batch)) * n
                count += n
        return total / count

    before = probe_loss(student)
    metadata = {'training_partition': 'train', 'objective': 'standardized_shared_Basset_feature_MSE',
                'target_width': 1000, 'teacher_parent_sha256': teacher.backbone.transfer['parent_sha256'],
                'stats_rows': len(ids), 'stats_sequence_hashes': probe['sequence_hash'].tolist(),
                'seed': seed, 'data_sha256': provenance['data_sha256'],
                'source_hashes': provenance['source_hashes'], 'task': 'feature_pretraining',
                'head_kind': 'temporary_projection', 'padding_policy': 'mask_aware',
                'official_test_used': False, 'mpra_labels_in_objective': False}
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=.01)
    atomic_json(out / 'phase.json', {'phase': 'feature_fit', 'started_unix': time.time()})
    fit_started = time.monotonic()
    result = fit(student, train_loader, None, optimizer, loss_fn, None,
                 epochs=epochs, patience=0, grad_clip=1., accumulation_steps=1,
                 precision='bf16', device=device, max_steps=max_steps,
                 checkpoint_dir=out, metadata=metadata, base_lr=3e-4)
    fit_seconds = time.monotonic() - fit_started
    after = probe_loss(student)
    if not np.isfinite(after) or after >= before:
        raise ValueError('feature fit did not improve train-only probe loss; no fine-tuning admission')
    payload = {'format': 'gated_basset_features_v1',
               'encoder_state': {k: v.detach().cpu() for k, v in student.encoder.state_dict().items()},
               'metadata': metadata}
    # Only a completed fit is exported; partial checkpoints remain available for audit.
    torch.save(payload, out / 'encoder.pt')
    report = {'status': 'completed', 'epochs': len(result['history']), 'steps': result['steps'],
              'fit_seconds': fit_seconds, 'steps_per_epoch': len(train_loader),
              'probe_before': before, 'probe_after': after, 'probe_scope': 'train_only_not_quality_metric',
              'elapsed_seconds': time.monotonic() - started,
              'encoder_sha256': sha256_file(out / 'encoder.pt'), **metadata}
    atomic_json(out / 'result.json', report)
    return report
