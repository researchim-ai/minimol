#!/usr/bin/env python3
"""Train-only feature transfer and bounded fine-tuning of the compact GatedReg."""
import argparse
from pathlib import Path

from minimol.tracking import sha256_file
from minimol.training.reg_array_data import load_cache
from minimol.training.reg_feature_gated_engine import train_feature_gated_recipe
from minimol.training.reg_feature_transfer import pretrain_encoder
from minimol.training.reg_length_train import grouped_loader
from minimol.training.train_tiny_screen import screen_provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['pretrain', 'finetune'], required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--initialization')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--epochs', type=int, required=True)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--stop-after-epochs', type=int)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.phase == 'finetune' and (not a.initialization or a.max_steps is not None):
        p.error('finetune requires initialization and does not accept max-steps')
    if a.phase == 'pretrain' and (a.resume or a.initialization or a.stop_after_epochs):
        p.error('pretrain does not accept fine-tuning/resume arguments')
    manifest, partitions = load_cache(a.cache)
    provenance = screen_provenance(Path(a.data), Path(a.split))
    if (provenance['data_sha256'] != manifest['data_sha256']
            or provenance['source_hashes'] != manifest['source_hashes']):
        raise ValueError('cache no longer matches original data/code/split')
    paths = [
        'scripts/train_reg_features.py', 'src/minimol/training/reg_feature_transfer.py',
        'src/minimol/training/reg_feature_gated_engine.py',
        'src/minimol/models/reg_gated.py', 'src/minimol/models/tiny_screen.py',
        'src/minimol/models/blocks.py', 'src/minimol/models/reg_author_fresh.py',
        'src/minimol/models/reg_author_transfer.py', 'src/minimol/models/specialist_adapters.py',
        'src/minimol/training/reg_array_data.py', 'src/minimol/training/reg_array_train.py',
        'src/minimol/training/reg_length_train.py', 'src/minimol/training/reg_length_batches.py',
        'src/minimol/training/reg_assay_objectives.py', 'src/minimol/training/loop.py',
        'src/minimol/training/checkpoint.py', 'artifacts/basset_transfer_audit_v1/parent.pkl',
        'artifacts/specialist_sources_v1/malinois_checkpoint.pt',
        'artifacts/specialist_sources_v1/boda2/boda/model/basset.py',
        'artifacts/specialist_sources_v1/boda2/boda/model/custom_layers.py',
        'artifacts/specialist_sources_v1/boda2/boda/model/loss_functions.py',
        'artifacts/specialist_sources_v1/boda2/boda/common/constants.py',
    ]
    provenance['source_hashes'].update({name: sha256_file(name) for name in paths})
    provenance['source_hashes']['array_manifest'] = sha256_file(Path(a.cache) / 'manifest.json')
    out = Path(a.out)
    if a.phase == 'pretrain':
        pretrain_encoder(partitions['train'], out, provenance=provenance,
                         epochs=a.epochs, seed=a.seed, max_steps=a.max_steps)
    else:
        initialization = Path(a.initialization)
        provenance['source_hashes']['encoder_initialization'] = sha256_file(initialization)
        if a.resume and not (out / 'checkpoint_last.pt').is_file():
            raise ValueError('explicit resume checkpoint is missing')
        train_feature_gated_recipe(
            'gated_positional', partitions, manifest['assays'], out,
            provenance=provenance, split_version=manifest['split_version'],
            seed=a.seed, epochs=a.epochs, patience=a.patience,
            initialization=initialization, stop_after_epochs=a.stop_after_epochs,
            resume_from=out / 'checkpoint_last.pt' if a.resume else None,
            loader_factory=grouped_loader, pipeline='reg_length_grouped_v1')


if __name__ == '__main__':
    main()
