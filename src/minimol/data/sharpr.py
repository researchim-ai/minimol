"""Measured SHARPR constructs, grouped parents and train-only count normalization."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.data.sequences import reverse_complement, sequence_hash
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

CONTEXTS = ['sharpr2016:K562:minP', 'sharpr2016:HepG2:minP',
            'sharpr2016:K562:SV40P', 'sharpr2016:HepG2:SV40P']
ROOT = 'Scaleup_counts_sequences/'


def canonical(s):
    return min(sequence_hash(s), sequence_hash(reverse_complement(s)))


def grouped_splits(frame):
    parents = frame[['parent_id', 'chromosome', 'start', 'end']].drop_duplicates('parent_id').reset_index(drop=True)
    lookup = dict(zip(parents['parent_id'], parents.index, strict=True))
    roots = list(range(len(parents)))

    def find(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    def union(a, b):
        roots[find(b)] = find(a)

    for _, subset in parents.groupby('chromosome', sort=False):
        right, owner = -1, None
        for row in subset.sort_values(['start', 'end']).itertuples():
            if row.start < right:
                union(row.Index, owner)
                right = max(right, row.end)
            else:
                right, owner = row.end, row.Index
    owners = {}
    for row in frame[['parent_id', 'canonical_hash']].itertuples(index=False):
        node = lookup[row.parent_id]
        if row.canonical_hash in owners:
            union(node, owners[row.canonical_hash])
        owners[row.canonical_hash] = node
    result = frame.copy()
    result['group_id'] = result['parent_id'].map(lambda p: 'sharpr-component:'+str(find(lookup[p])))
    chrom = result['chromosome']
    result['split'] = np.where(chrom.isin(['7', '13']), 'test',
                       np.where(chrom.isin(['19', '21', 'X']), 'validation', 'train'))
    priority = result['split'].map({'train': 0, 'validation': 1, 'test': 2})
    maximum = priority.groupby(result['group_id']).transform('max')
    result.loc[priority < maximum, 'split'] = 'quarantine'
    return result


def contained_keys(patterns, queries):
    """Return canonical145bp patterns contained in forward/RC queries, no labels."""
    patterns = set(patterns)
    if any(len(s) != 145 for s in patterns):
        raise ValueError('SHARPR patterns must be145bp')
    oriented = patterns | {reverse_complement(s) for s in patterns}
    prefix = {s[:32] for s in oriented}
    found = set()
    short = set()
    for query in queries:
        if len(query) < 145:
            short.add(query)
            short.add(reverse_complement(query))
            continue
        for i in range(len(query)-144):
            if query[i:i+32] in prefix:
                window = query[i:i+145]
                if window in oriented:
                    found.add(canonical(window))
    # Unusually short Gosai constructs: also reject a SHARPR tile containing them.
    if short:
        if any(len(s) < 32 for s in short):
            raise ValueError('short held sequence needs a separately bounded containment policy')
        buckets = {}
        for s in short:
            buckets.setdefault(s[:32], []).append(s)
        minimum = min(map(len, short))
        for pattern in patterns:
            for i in range(146-minimum):
                candidates = buckets.get(pattern[i:i+32], [])
                if any(pattern.startswith(s, i) for s in candidates):
                    found.add(canonical(pattern))
                    break
    return found


def count_target(dna, rna1, rna2, train, minimum=20):
    """Normalize ONLY on training QC rows, retaining RNA-zero negatives."""
    dna, rna1, rna2 = [np.asarray(v, dtype=float) for v in [dna, rna1, rna2]]
    if any(not np.isfinite(v).all() or (v < 0).any() for v in [dna, rna1, rna2]):
        raise ValueError('nonnegative finite counts required')
    valid = dna >= minimum
    fit = np.asarray(train, dtype=bool) & valid
    if not fit.any() or not rna1[fit].sum() or not rna2[fit].sum():
        raise ValueError('nonempty positive-count training pool required')
    totals = [float(v[fit].sum()+fit.sum()) for v in [dna, rna1, rna2]]
    a = np.log2((rna1+1)/totals[1])-np.log2((dna+1)/totals[0])
    b = np.log2((rna2+1)/totals[2])-np.log2((dna+1)/totals[0])
    target = ((a+b)/2).astype(np.float32)
    target[~valid] = 0
    return target, valid, {'train_rows': int(fit.sum()), 'train_pc1_totals': totals}


def validate_tiling(positions, sequences):
    if (len(positions) != len(sequences) or not positions or
            positions != sorted(set(positions)) or min(positions) < 0 or max(positions) > 30):
        raise ValueError('invalid measured tile positions')
    for left, right, a, b in zip(positions[:-1], positions[1:], sequences[:-1], sequences[1:], strict=True):
        offset = 5*(right-left)
        if offset < 145 and a[offset:] != b[:-offset]:
            raise ValueError('measured tile sequences contradict declared positions')
    return 31-len(positions)


def read_counts(archive, name, ids):
    with archive.open(ROOT+name) as f:
        frame = pd.read_csv(f, sep='\t', skiprows=1, names=['id', 'count'])
    if frame['id'].duplicated().any() or not set(frame['id']) <= set(ids):
        raise ValueError('duplicate or unknown count IDs')
    values = frame.set_index('id')['count'].reindex(ids, fill_value=0).to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError('counts must be nonnegative integers')
    return values


def prepare(archive_path, out, *, gosai_raw='data/raw/malinois', gosai_cache='data/processed/malinois_full_author_v1'):
    out = Path(out)
    if out.exists():
        raise ValueError('prepared SHARPR already exists')
    digest = sha256_file(archive_path)
    if digest != '5dfd1d3750a3d4bdec2b505a25613ae377ceb45de2f3618de37be95bdabff903':
        raise ValueError('pinned SHARPR archive changed')
    with zipfile.ZipFile(archive_path) as z:
        parts = []
        for design in [1, 2]:
            with z.open(ROOT+f'ScaleUpDesign{design}.sequences.txt') as f:
                p = pd.read_csv(f, sep='\t', names=['id', 'sequence'])
            with z.open(ROOT+f'coords_ScaleUpDesign{design}_hg19.txt') as f:
                coordinates = pd.read_csv(f, sep='\t', names=['parent', 'chromosome', 'start', 'end']).set_index('parent')
            if not p['sequence'].str.fullmatch('[ACGTN]{145}').all() or p['id'].duplicated().any():
                raise ValueError('unique measured145bp ACGTN constructs required')
            pieces = p['id'].str.rsplit('_', n=3, expand=True)
            p['parent'] = pieces[0]+'_'+pieces[2]+'_'+pieces[3]
            p['tile'] = pieces[1].astype(int)
            p = p.join(coordinates, on='parent', validate='many_to_one')
            if p[['chromosome', 'start', 'end']].isna().any().any() or not ((p['end']-p['start']) == 295).all():
                raise ValueError('verified295bp parent coordinates required')
            p['chromosome'] = p['chromosome'].str.removeprefix('chr').str.upper()
            if not set(p['chromosome']) <= {str(i) for i in range(1, 23)} | {'X', 'Y'}:
                raise ValueError('unknown chromosome')
            for _, tiles in p.sort_values('tile').groupby('parent', sort=False):
                validate_tiling(tiles['tile'].tolist(), tiles['sequence'].tolist())
            p['design'] = design
            p['parent_id'] = str(design)+':'+p['parent']
            p['object_id'] = str(design)+':'+p['id']
            p['canonical_hash'] = p['sequence'].map(canonical)
            parts.append(p)
        frame = grouped_splits(pd.concat(parts, ignore_index=True))
        held, held_hashes = [], {}
        for split in ['validation', 'test']:
            for path in sorted((Path(gosai_raw)/'data').glob(split+'-*.parquet')):
                held_hashes[str(path)] = sha256_file(path)
                held.extend(pd.read_parquet(path, columns=['sequence'])['sequence'])
        held_matches = contained_keys(frame['sequence'].unique(), held)
        denied = set(frame.loc[frame['canonical_hash'].isin(held_matches) & (frame['split'] == 'train'), 'group_id'])
        frame.loc[frame['group_id'].isin(denied) & (frame['split'] == 'train'), 'split'] = 'quarantine'
        normalizers = {}
        for design in [1, 2]:
            rows = np.flatnonzero(frame['design'].to_numpy() == design)
            part = frame.iloc[rows]
            ids = part['id'].tolist()
            train = part['split'].eq('train').to_numpy()
            for promoter in ['minP', 'SV40P']:
                dna = read_counts(z, f'DNACOUNTS/ScaleUpDesign{design}_{promoter}_Plasmid.counts', ids)
                for cell in ['K562', 'HepG2']:
                    directory = 'K562' if cell == 'K562' else 'HEPG2'
                    rna = [read_counts(z, f'{directory}/{cell}_ScaleUpDesign{design}_{promoter}_mRNA_Rep{rep}.counts', ids) for rep in [1, 2]]
                    context = CONTEXTS.index(f'sharpr2016:{cell}:{promoter}')
                    y, valid, norm = count_target(dna, *rna, train)
                    if f'y{context}' not in frame:
                        frame[f'y{context}'] = np.float32(0)
                        frame[f'mask{context}'] = False
                    frame.loc[rows, f'y{context}'] = y
                    frame.loc[rows, f'mask{context}'] = valid
                    normalizers[f'design{design}:{cell}:{promoter}'] = norm
    mask_columns = [f'mask{i}' for i in range(4)]
    excluded = int((~frame[mask_columns].any(axis=1)).sum())
    frame = frame.loc[frame[mask_columns].any(axis=1)].copy()
    for split in ['train', 'validation', 'test']:
        here = frame.loc[frame['split'] == split]
        other = frame.loc[frame['split'].isin({'train', 'validation', 'test'}-{split})]
        if set(here['group_id']) & set(other['group_id']) or set(here['canonical_hash']) & set(other['canonical_hash']):
            raise ValueError('SHARPR group/canonical split leakage')
    train = frame.loc[frame['split'] == 'train']
    raw_train = []
    for path in sorted((Path(gosai_raw)/'data').glob('train-*.parquet')):
        raw_train.extend(pd.read_parquet(path, columns=['sequence'])['sequence'])
    shared = contained_keys(train['sequence'].unique(), raw_train)
    manifest = {'version': 'sharpr_grouped_v1', 'contexts': CONTEXTS, 'source_sha256': digest,
        'importer_sha256': sha256_file(__file__), 'rows': len(frame),
        'source_constructs_with_N': int(frame['sequence'].str.contains('N').sum()),
        'source_missing_tile_positions': int(sum(31*part['parent'].nunique()-len(part) for part in parts)),
        'split_rows': frame['split'].value_counts().to_dict(),
        'split_locus_components': frame.groupby('split')['group_id'].nunique().to_dict(),
        'split_canonical_constructs': frame.groupby('split')['canonical_hash'].nunique().to_dict(),
        'split_observed_context_measurements': {split: int(g[mask_columns].to_numpy().sum()) for split, g in frame.groupby('split')},
        'train_constructs_contained_in_raw_Gosai_train_or_containing_short_train': len(shared),
        'gosai_heldout_exact_containment_matches': len(held_matches), 'gosai_heldout_train_components_quarantined': len(denied),
        'gosai_heldout_metadata_sha256': held_hashes, 'gosai_activity_columns_read': False,
        'DNA_minimum': 20, 'RNA_minimum': 0, 'excluded_all_lowDNA_rows': excluded,
        'target_definition': 'mean two log2RNA/DNA ratios; pseudocount1; depth totals fit only on train DNA>=20 per design/cell/promoter',
        'normalizers': normalizers, 'assembly': 'hg19', 'length': 145,
        'split_policy': 'chr7/13 test; chr19/21/X validation; remainingtrain; overlapping295bp parents+exactRC groups',
        'limitations': 'Exact/RC/containment and parental overlaps audited; no general near-homology independence or published-score replication claimed',
        'license_status': 'LOCAL_USE', 'redistribution': 'no',
        'rights': 'Public author supplementary data/GSE71279; NCBI no added restriction, submitter rights still apply; not a CC-BY assertion'}
    out.mkdir(parents=True)
    frame.drop(columns=['parent']).to_parquet(out/'data.parquet', index=False)
    manifest['data_sha256'] = sha256_file(out/'data.parquet')
    atomic_json(out/'manifest.json', manifest)
    return manifest
