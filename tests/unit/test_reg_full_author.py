import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from minimol.models.reg_gated import GatedReg
from minimol.training.reg_author_split_data import (
    ERRORS,
    TARGETS,
    build_author_cache,
    frame_arrays,
    load_author_cache,
    load_public_frame,
)
from minimol.training.reg_full_author_engine import train_full_author


def frame(chrom, seed=3):
    rng = np.random.default_rng(seed)
    seq = [''.join(rng.choice(list('ACGT'), 32)) for _ in range(6)]
    return pd.DataFrame({'id': [f'{chrom}:{1000 + i*1000}:A:T' for i in range(6)],
        'chromosome': chrom, 'sequence': seq,
        **{k: rng.normal(size=6) for k in TARGETS}, **{k: np.full(6, .2) for k in ERRORS}})


def test_full_cache_uses_all_eligible_rows_and_never_parses_test(tmp_path):
    raw = tmp_path / 'raw'
    (raw / 'data').mkdir(parents=True)
    (raw / 'provenance.json').write_text('{}')
    train = frame('1')
    train.loc[1, ERRORS[0]] = 1.  # Strict author-style threshold excludes whole row.
    train.loc[2, TARGETS[2]] = np.nan
    train.to_parquet(raw / 'data/train-00000.parquet')
    frame('19', 7).to_parquet(raw / 'data/validation-00000.parquet')
    (raw / 'data/test-00000.parquet').write_bytes(b'not parsed during cache preparation')
    manifest = build_author_cache(raw, tmp_path / 'cache')
    assert manifest['counts']['train']['source_rows'] == 6
    assert manifest['counts']['train']['quality_rows'] == 4
    assert not manifest['test_labels_parsed']
    _, arrays = load_author_cache(tmp_path / 'cache')
    assert len(arrays['train']['y']) == 4
    assert len(arrays['validation']['y']) == 6
    assert set(arrays) == {'train', 'validation'}
    assert arrays['train']['mask'].all()
    train['chromosome'] = '7'
    train.to_parquet(raw / 'data/train-00000.parquet')
    with pytest.raises(ValueError, match='held-out chromosomes'):
        load_public_frame(raw, 'train')


def test_full_training_resume_and_test_exclusion(tmp_path):
    a = frame('1')
    a['sequence_hash'] = [str(i) for i in range(6)]
    a['group_id'] = [f'1:{i}' for i in range(6)]
    arrays = {s: frame_arrays(a) for s in ['train', 'validation']}
    init = tmp_path / 'encoder.pt'
    torch.save({'format': 'gated_basset_features_v1', 'encoder_state': GatedReg().encoder.state_dict(),
                'metadata': {'training_partition': 'train'}}, init)
    manifest = {'assays': ['A', 'B', 'C'], 'data_sha256': 'a'*64, 'split_version': 'fixture'}
    kw = dict(initialization=init, provenance={'fixture': 'same'}, epochs=3, patience=0, batch_size=3)
    train_full_author(arrays, manifest, tmp_path / 'whole', **kw)
    train_full_author(arrays, manifest, tmp_path / 'split', stop_after_epochs=1, **kw)
    assert not (tmp_path / 'split/training_result.json').exists()
    train_full_author(arrays, manifest, tmp_path / 'split', resume=True, **kw)
    x = torch.load(tmp_path / 'whole/checkpoint_last.pt', weights_only=False)
    y = torch.load(tmp_path / 'split/checkpoint_last.pt', weights_only=False)
    for k, v in x['model_state'].items():
        torch.testing.assert_close(v, y['model_state'][k], rtol=0, atol=0)
    r = json.loads((tmp_path / 'split/training_result.json').read_text())
    assert r['status'] == 'completed' and r['test_labels_used'] is False
    with pytest.raises(ValueError, match='only public train/validation'):
        train_full_author({**arrays, 'test': arrays['train']}, manifest, tmp_path / 'bad', **kw)


@pytest.mark.skipif(not Path('artifacts/specialist_sources_v1/malinois_checkpoint.pt').exists(),
                    reason='optional author weights absent')
def test_published_wrapper_matches_author_200bp_and_variable_padding():
    from minimol.models.reg_published_malinois import PublishedMalinois
    model = PublishedMalinois().eval()
    x = torch.nn.functional.one_hot(torch.arange(200) % 4, 5).T[None].float()
    full = model.construct(x)
    with torch.no_grad():
        expected = (model.network(full) + model.network(full.flip([1, 2]))) / 2
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        padded = x.clone()
        padded[:, :, 152:] = 19.
        mask = torch.arange(200)[None] < 152
        torch.testing.assert_close(model(padded, mask), model(x[:, :, :152]), rtol=0, atol=0)
