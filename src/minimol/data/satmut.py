"""Experimental MPRA variant effects with verified reference contexts and element holdouts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def prepare_satmut(raw, out, *, split_config, replay_source):
    raw, out = Path(raw), Path(out)
    if out.exists():
        raise ValueError('prepared mutation data already exists')
    config = json.loads(Path(split_config).read_text())
    provenance = json.loads((raw / 'provenance.json').read_text())
    for name, digest in provenance['file_sha256'].items():
        if sha256_file(raw / name) != digest:
            raise ValueError('variant source changed: ' + name)
    references = json.loads((raw / 'references.json').read_text())
    if (references['variant_table_sha256'] != sha256_file(raw / 'elements.tsv.gz')
            or references['split_config_sha256'] != sha256_file(split_config)):
        raise ValueError('reference reconstruction identity changed')
    source = pd.read_csv(raw / 'elements.tsv.gz', sep='\t', dtype={'Chrom': str}, low_memory=False)
    # The two genome builds are coordinate views of the SAME observations.
    build = source.loc[source['Release'] == 'GRCh37'].copy()
    primary = build.loc[build['Element'].isin(config['primary_elements'])].copy()
    keep = (primary['Ref'].isin(list('ACGT')) & primary['Alt'].isin(list('ACGT'))
            & (primary['Ref'] != primary['Alt']) & primary['Pos'].notna()
            & np.isfinite(primary['Coefficient']) & np.isfinite(primary['pValue'])
            & primary['pValue'].between(0, 1) & (primary['Barcodes'] >= config['min_barcodes']))
    retained = primary.loc[keep].copy()
    contexts = sorted({x['context'] for x in config['primary_elements'].values()})
    rows, parents = [], []
    for element, info in config['primary_elements'].items():
        reference = references['references'][element]
        if reference['ref_mismatch_positions']:
            raise ValueError('reference base audit failed: ' + element)
        sequence = reference['sequence']
        parents.append({'reference_id': element, 'sequence': sequence, **reference})
        selected = retained.loc[retained['Element'] == element]
        if selected.empty:
            raise ValueError('primary element has no retained measured substitutions: ' + element)
        for r in selected.itertuples():
            position = int(r.Pos) - reference['start_one_based']
            if not 0 <= position < len(sequence) or sequence[position] != r.Ref:
                raise ValueError('REF does not match reconstructed DNA')
            alternate = sequence[:position] + r.Alt + sequence[position+1:]
            rows.append({'variant_id': f'{element}:{int(r.Pos)}:{r.Ref}>{r.Alt}',
                'reference_id': element, 'family': info['family'], 'cell': info['cell'],
                'condition': info['condition'], 'context': info['context'],
                'context_id': contexts.index(info['context']), 'split': info['split'],
                'reference_sequence': sequence, 'alternative_sequence': alternate,
                'position_zero_based': position, 'genomic_position_one_based': int(r.Pos),
                'ref': r.Ref, 'alt': r.Alt, 'alt_index': 'ACGT'.index(r.Alt),
                'delta': float(r.Coefficient), 'p_value': float(r.pValue),
                'barcodes': int(r.Barcodes), 'dna_count': float(r.DNA), 'rna_count': float(r.RNA),
                'label_kind': 'experimental_linear_model_log2_variant_coefficient',
                'assembly': 'GRCh37', 'context_orientation': 'genomic_forward'})
    variants = pd.DataFrame(rows)
    if variants['variant_id'].duplicated().any():
        raise ValueError('duplicate variant observations')
    for role in ['train', 'validation', 'test']:
        here = variants.loc[variants['split'] == role]
        elsewhere = variants.loc[variants['split'] != role]
        if set(here['family']) & set(elsewhere['family']):
            raise ValueError('element family split leakage')
    train_contexts = set(variants.loc[variants['split'] == 'train', 'context'])
    if not set(variants.loc[variants['split'] != 'train', 'context']) <= train_contexts:
        raise ValueError('primary held-out context has no training support')
    replay_source = Path(replay_source)
    replay_manifest = json.loads((replay_source / 'manifest.json').read_text())
    if sha256_file(replay_source / 'data.parquet') != replay_manifest['data_sha256']:
        raise ValueError('activity replay data changed')
    activity = pd.read_parquet(replay_source / 'data.parquet')
    activity = activity.loc[activity['split'] == 'train'].copy()
    discard = np.zeros(len(activity), dtype=bool)
    for reference in references['references'].values():
        if reference['split'] == 'train':
            continue
        same = activity['chromosome'] == reference['grch38_chromosome']
        overlap = ((activity['start'] < reference['grch38_end_exclusive'] + 200)
                   & (activity['end'] > reference['grch38_start_zero_based'] - 200))
        discard |= (same & overlap).to_numpy()
    replay = activity.loc[~discard].copy()
    out.mkdir(parents=True)
    variants.to_parquet(out / 'variants.parquet', index=False)
    replay.to_parquet(out / 'activity_replay.parquet', index=False)
    atomic_json(out / 'parents.json', parents)
    manifest = {'version': 'satmut_decision_v1', 'contexts': contexts,
        'activity_contexts': replay_manifest['contexts'],
        'counts': variants['split'].value_counts().to_dict(), 'variants': len(variants),
        'families': variants.groupby('split')['family'].nunique().to_dict(),
        'source_rows_all_coordinate_views': len(source), 'source_grch37_rows': len(build),
        'primary_rows_before_snv_quality_filter': len(primary),
        'excluded_primary_non_snv_or_low_quality': int((~keep).sum()),
        'primary_elements': list(config['primary_elements']),
        'min_barcodes': config['min_barcodes'], 'reference_base_mismatches': 0,
        'replay_rows': len(replay), 'replay_rows_purged_near_held_elements': int(discard.sum()),
        'replay_guard_bp': 200, 'replay_source_sha256': replay_manifest['data_sha256'],
        'variants_sha256': sha256_file(out / 'variants.parquet'),
        'replay_sha256': sha256_file(out / 'activity_replay.parquet'),
        'parents_sha256': sha256_file(out / 'parents.json'),
        'source_provenance_sha256': sha256_file(raw / 'provenance.json'),
        'reference_lock_sha256': sha256_file(raw / 'references.json'),
        'split_config_sha256': sha256_file(split_config),
        'source_label': 'fitted experimental log2 variant-effect coefficients, not isolated-mutant raw activities',
        'uncertainty_scope': 'empirical held-element calibration; no IID or distribution-free coverage claim',
        'off_target_selectivity_truth_available': False, 'license_status': 'LOCAL_USE'}
    atomic_json(out / 'manifest.json', manifest)
    return manifest


def load_satmut(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, key in [('variants.parquet', 'variants_sha256'),
                      ('activity_replay.parquet', 'replay_sha256'), ('parents.json', 'parents_sha256')]:
        if sha256_file(root / name) != manifest[key]:
            raise ValueError('prepared variant data changed: ' + name)
    return (pd.read_parquet(root / 'variants.parquet'),
            pd.read_parquet(root / 'activity_replay.parquet'), manifest)
