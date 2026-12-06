import torch


def test_gated_training_records_strict_identity(tmp_path):
    import numpy as np

    from minimol.training.reg_gated_loss_engine import train_gated_loss_recipe
    from minimol.training.reg_length_train import grouped_loader
    arrays = {s: {'codes': np.tile(np.arange(32, dtype=np.uint8) % 4, (3, 1)),
        'lengths': np.full(3, 32), 'y': np.tile([.2, .4, .6], (3, 1)), 'mask': np.ones((3, 3), bool),
        **{k: np.arange(3).astype(str) for k in ['sequence_hash', 'group_id', 'locus_group']}}
        for s in ['train', 'validation', 'calibration']}
    report = train_gated_loss_recipe('gated_positional', arrays, ['A', 'B', 'C'], tmp_path/'run',
        provenance={'data_sha256': 'a'*64, 'source_hashes': {'fixture': 'same'}},
        split_version='fixture', epochs=2, patience=0, batch_size=3, loader_factory=grouped_loader)
    assert report['param_count'] == 915375
    assert report['parameter_cap'] == 1000000
    metadata = torch.load(tmp_path/'run/checkpoint_best.pt', weights_only=False)['metadata']
    assert metadata['model_family'] == 'gated_reg_v1'
    assert metadata['channels'] == 144

    assert metadata['objective_version'] == 'l1_5kl_brier_v1'
    assert report['activity_l1_weight'] == 1.
    assert report['assay_kl_weight'] == 5.
