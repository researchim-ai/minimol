"""Coordinate-view deduplication, allele reconstruction and replay locus isolation."""
import json

import pandas as pd
import pytest

from minimol.data.satmut import load_satmut, prepare_satmut
from minimol.tracking import sha256_file


def fixture_source(tmp_path):
    raw, replay = tmp_path/'raw', tmp_path/'replay'
    raw.mkdir()
    replay.mkdir()
    config = {'min_barcodes': 10, 'primary_elements': {}}
    references, rows = {}, []
    for i, role in enumerate(['train', 'validation', 'test'], 1):
        element = f'e{i}'
        info = dict(family=element, cell='c', condition='standard', context='c', split=role)
        config['primary_elements'][element] = info
        references[element] = dict(sequence='ACGT'*10, start_one_based=100, ref_mismatch_positions=[],
            grch38_chromosome=f'chr{i}', grch38_start_zero_based=99, grch38_end_exclusive=139, **info)
        for build in ['GRCh37', 'GRCh38']:
            rows.append(dict(Chrom=str(i), Pos=100, Ref='A', Alt='C', Barcodes=10,
                DNA=100, RNA=90, Coefficient=-.2, pValue=.01, Element=element, Release=build))
    rows.append({**rows[0], 'Alt': '-'})
    rows.append({**rows[0], 'Alt': 'G', 'Barcodes': 9})
    pd.DataFrame(rows).to_csv(raw/'elements.tsv.gz', sep='\t', index=False)
    config_file = tmp_path/'split.json'
    config_file.write_text(json.dumps(config))
    (raw/'provenance.json').write_text(json.dumps({'file_sha256': {'elements.tsv.gz': sha256_file(raw/'elements.tsv.gz')}}))
    (raw/'references.json').write_text(json.dumps({'variant_table_sha256': sha256_file(raw/'elements.tsv.gz'),
        'split_config_sha256': sha256_file(config_file), 'references': references}))
    pd.DataFrame([dict(sequence='ACGT'*50, split='train', context_id=0, activity=1.,
        chromosome=f'chr{i}', start=100, end=300) for i in [1, 2, 3]]).to_parquet(replay/'data.parquet')
    (replay/'manifest.json').write_text(json.dumps({'contexts': ['c'], 'data_sha256': sha256_file(replay/'data.parquet')}))
    return raw, replay, config_file


def test_preparation_preserves_single_observations_and_purges_replay(tmp_path):
    raw, replay, config = fixture_source(tmp_path)
    out = tmp_path/'prepared'
    m = prepare_satmut(raw, out, split_config=config, replay_source=replay)
    variants, activity, _ = load_satmut(out)
    assert m['variants'] == 3  # not six coordinate views, no deletion/low-barcode row
    assert m['excluded_primary_non_snv_or_low_quality'] == 2
    assert m['replay_rows_purged_near_held_elements'] == 2
    assert list(activity['chromosome']) == ['chr1']
    assert variants.groupby('family')['split'].nunique().max() == 1
    for r in variants.itertuples():
        assert sum(a != b for a, b in zip(r.reference_sequence, r.alternative_sequence, strict=True)) == 1
        assert r.alternative_sequence[r.position_zero_based] == r.alt
    with pytest.raises(ValueError):
        prepare_satmut(raw, out, split_config=config, replay_source=replay)
    with (out/'parents.json').open('a') as f:
        f.write(' ')
    with pytest.raises(ValueError):
        load_satmut(out)


def test_reference_mismatch_is_rejected(tmp_path):
    raw, replay, config = fixture_source(tmp_path)
    refs = json.loads((raw/'references.json').read_text())
    refs['references']['e1']['sequence'] = 'T'+'ACGT'*10
    (raw/'references.json').write_text(json.dumps(refs))
    with pytest.raises(ValueError, match='REF does not match'):
        prepare_satmut(raw, tmp_path/'bad', split_config=config, replay_source=replay)
