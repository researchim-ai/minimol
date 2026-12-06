"""Local MPRA measured-evidence reasoning, not prediction of unknown activity."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from minimol.data.inner_split import load_inner_split
from minimol.decision_lora import DecisionRecord, Option, canonical, fingerprint, load_records

ASSAYS = ('K562', 'HepG2', 'SK-N-SH')


def build_evidence(data, split, out, *, train_groups=2000, development_groups=128, calibration_groups=128, seed=11):
    out = Path(out)
    if out.exists():
        raise ValueError('evidence output must be a new directory')
    manifest, assignments = load_inner_split(Path(split))
    if manifest['version'] != 'malinois_inner_v2' or manifest['data_sha256'] != fingerprint(data):
        raise ValueError('require matching interval/RC-aware v2 assignments and data hash')
    if assignments.groupby('locus_group').partition.nunique().max() > 1:
        raise ValueError('components cross partitions; need a separate audited block-unit definition')
    frame = pd.read_parquet(data, columns=['sequence_hash','assay','y_log2fc','y_se','valid_y'], filters=[('split','==','train')])
    frame = frame.loc[frame.valid_y & frame.y_log2fc.notna()]
    values = frame.pivot_table(index='sequence_hash', columns='assay', values='y_log2fc', aggfunc='mean')
    errors = frame.pivot_table(index='sequence_hash', columns='assay', values='y_se', aggfunc='mean')
    # Same native table normalization as source; only fully observed states in this first importer.
    values = values.reindex(columns=ASSAYS).dropna()
    joined = assignments.merge(values.reset_index(), on='sequence_hash', validate='one_to_one')
    budgets = {'inner_train': train_groups, 'development': development_groups, 'calibration': calibration_groups}
    limits = {}
    selected_groups = {}
    for partition, budget in budgets.items():
        if budget < 1:
            raise ValueError('group budgets must be positive')
        groups = sorted(joined.loc[joined.partition == partition, 'locus_group'].unique())[:budget]
        if len(groups) != budget:
            raise ValueError('not enough independent fully observed groups')
        limits[partition] = set(groups)
        selected_groups[partition] = len(groups)
    rng = random.Random(seed)
    records = []
    # Take one sequence per component, retaining the original group assignment before questions.
    for _, row in joined.sort_values('sequence_hash').drop_duplicates('locus_group').iterrows():
        partition = row['partition']
        if partition not in limits or row['locus_group'] not in limits[partition]:
            continue
        sequence_id = str(row['sequence_hash'])
        split_name = 'train' if partition == 'inner_train' else partition
        observations = []
        for assay in ASSAYS:
            se = errors.at[sequence_id, assay] if sequence_id in errors.index and assay in errors else None
            observations.append({'assay': assay, 'activity_log2fc': float(row[assay]),
                                 'standard_error': float(se) if pd.notna(se) else None})
        state = {'observations': observations, 'activity_threshold': .75,
                 'evidence_kind': 'known measured MPRA summaries; not forecasts'}
        best = max(ASSAYS, key=lambda a: row[a])
        left = float(row['K562'])
        tasks = [
            ('measured_assay_choice','choice',
             'Which assay has the highest supplied measured point estimate? Ignore statistical significance; do not predict a new measurement.',
             list(ASSAYS), best, None),
            ('measured_threshold_boolean','boolean',
             'Is the supplied K562 activity_log2fc strictly greater than activity_threshold?',
             [False,True], left > .75, None),
            ('measured_ordinal_score','ordinal_score',
             'Categorize the supplied K562 point estimate: low below 0; medium from 0 inclusive to 1 exclusive; high from 1 inclusive.',
             ['low','medium','high'], 'low' if left < 0 else 'medium' if left < 1 else 'high', ['low','medium','high']),
        ]
        for task, kind, question, options, gold, bins in tasks:
            rng.shuffle(options)
            choices = [Option(code=chr(65+j), value=v, description=str(v)) for j,v in enumerate(options)]
            answer = next(c.code for c in choices if type(c.value) is type(gold) and c.value == gold)
            records.append(DecisionRecord(id=f'mpra:{sequence_id}:{task}', group_id='mpra:'+str(row['locus_group']),
                entity_ids=['mpra:'+sequence_id], split=split_name, task=task, kind=kind, track='evidence_decision',
                source='local_malinois_measured_summaries', license_status='LOCAL_USE', schema_version='minimol.decision.v1',
                units='log2 fold change', state=state, question=question, options=choices, ordinal_bins=bins, answer=answer,
                template_family='measured_v1', case_tags=['observed_point_estimates']))
    out.mkdir(parents=True)
    path = out/'train_dev_cal.jsonl'
    path.write_text(''.join(canonical(r.model_dump())+'\n' for r in records))
    load_records(path, required_splits=('train','development','calibration'))
    report = {'version':'minimol_measured_evidence_v1', 'source_sha256': fingerprint(data),
              'assignments_sha256': manifest['assignments_sha256'], 'artifact_sha256': fingerprint(path),
              'counts':dict(Counter(r.split for r in records)), 'groups':selected_groups,
              'license_status':'LOCAL_USE', 'test_used':False,
              'scope':'Reasoning over known measured values. Not unknown-outcome prediction. No independent external evaluation.',
              'template_holdout':False, 'coordinate_assumption':manifest['interval_assumption']}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--train-groups',type=int,default=2000)
    p.add_argument('--development-groups',type=int,default=128)
    p.add_argument('--calibration-groups',type=int,default=128)
    p.add_argument('--seed',type=int,default=11)
    print(json.dumps(build_evidence(**vars(p.parse_args())),indent=2))


if __name__ == '__main__':
    main()
