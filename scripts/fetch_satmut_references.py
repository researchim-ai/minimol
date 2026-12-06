#!/usr/bin/env python3
"""Fetch small hg19 reference intervals only; verify every published SNV REF base."""
import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--raw', default='data/raw/satmut_kircher2019')
p.add_argument('--split', default='configs/data/satmut_element_split.json')
a = p.parse_args()
raw = Path(a.raw)
out = raw / 'references.json'
if out.exists():
    raise ValueError('references already pinned; do not overwrite')
config = json.loads(Path(a.split).read_text())
parts = raw / 'reference_parts'
parts.mkdir(exist_ok=True)
identity = {'table': sha256_file(raw / 'elements.tsv.gz'), 'split': sha256_file(a.split)}
frame = pd.read_csv(raw / 'elements.tsv.gz', sep='\t', dtype={'Chrom': str}, low_memory=False)
original = frame.loc[frame['Release'] == 'GRCh37']
lifted = frame.loc[frame['Release'] == 'GRCh38']


def fetch(item):
    name, info = item
    part = parts / (name + '.json')
    if part.exists():
        cached = json.loads(part.read_text())
        if cached['identity'] != identity:
            raise ValueError('cached reference configuration changed')
        return name, cached['reference']
    rows = original.loc[(original['Element'] == name) & original['Pos'].notna()]
    if rows.empty or rows['Chrom'].nunique() != 1:
        raise ValueError('ambiguous source interval: ' + name)
    start, end = int(rows['Pos'].min()), int(rows['Pos'].max())
    chrom = 'chr' + rows['Chrom'].iloc[0].removeprefix('chr')
    if end - start + 1 > 1000:
        raise ValueError('unexpectedly large regulatory interval')
    url = f'https://api.genome.ucsc.edu/getData/sequence?genome=hg19;chrom={chrom};start={start-1};end={end}'
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Minimol research'}), timeout=30) as response:
                blob = json.loads(response.read(100000))
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    sequence = blob['dna'].upper()
    if len(sequence) != end - start + 1 or set(sequence) - set('ACGTN'):
        raise ValueError('invalid reference sequence')
    snv = rows.loc[rows['Ref'].isin(list('ACGT')) & rows['Alt'].isin(list('ACGT'))]
    mismatches = [int(r.Pos) for r in snv.itertuples() if sequence[int(r.Pos)-start] != r.Ref]
    lifted_rows = lifted.loc[(lifted['Element'] == name) & lifted['Pos'].notna()]
    reference = {'sequence': sequence, 'assembly': 'GRCh37', 'chromosome': chrom,
        'start_one_based': start, 'end_one_based': end, 'url': url,
        'source': 'UCSC hg19 reference genome interval; genomic-forward context, not full plasmid',
        'ref_mismatch_positions': sorted(set(mismatches)),
        'grch38_chromosome': 'chr' + lifted_rows['Chrom'].iloc[0].removeprefix('chr'),
        'grch38_start_zero_based': int(lifted_rows['Pos'].min())-1,
        'grch38_end_exclusive': int(lifted_rows['Pos'].max()), **info}
    atomic_json(part, {'identity': identity, 'reference': reference})
    print(json.dumps({'reference_cached': name, 'length': len(sequence),
                      'mismatched_positions': len(set(mismatches))}), flush=True)
    return name, reference


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    references = dict(pool.map(fetch, config['primary_elements'].items()))
atomic_json(out, {'version': 'satmut_hg19_reference_v1', 'references': references,
    'variant_table_sha256': sha256_file(raw / 'elements.tsv.gz'),
    'split_config_sha256': sha256_file(a.split),
    'license_scope': 'Local-use published MPRA effects and small GRCh37 reference intervals; attribution retained'})
print(json.dumps({'elements': len(references), 'bases': sum(len(x['sequence']) for x in references.values()),
                  'ref_mismatches': {k: v['ref_mismatch_positions'] for k, v in references.items() if v['ref_mismatch_positions']}}))
