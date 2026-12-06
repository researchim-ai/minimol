#!/usr/bin/env python3
"""Evaluate policy/evidence tasks without mixing their biological claims."""
import argparse
import json
from pathlib import Path

from minimol.data.decision_benchmark import solve_policy
from minimol.decision_lora import fingerprint, load_records, rescale_probabilities
from minimol.evaluation.decision_benchmark import evaluate, paired_comparison


def rule_value(record):
    if record.source == 'minimol_policy_v1':
        return solve_policy(record)
    if record.source != 'local_malinois_measured_summaries':
        raise ValueError('no rule solver registered for this source')
    state = record.state
    values = {o['assay']:o['activity_log2fc'] for o in state['observations']}
    if record.task == 'measured_assay_choice':
        return max(values,key=values.__getitem__)
    if record.task == 'measured_threshold_boolean':
        return values['K562'] > state['activity_threshold']
    if record.task == 'measured_ordinal_score':
        return 'low' if values['K562'] < 0 else 'medium' if values['K562'] < 1 else 'high'
    raise ValueError('unknown measured task')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--split',default='development',choices=['train','development','calibration','test'])
    p.add_argument('--predictions')
    p.add_argument('--kind',choices=['rule','uniform'])
    p.add_argument('--calibration')
    p.add_argument('--baseline')
    p.add_argument('--replicates',type=int,default=2000)
    args = p.parse_args()
    if bool(args.predictions) == bool(args.kind):
        p.error('choose exactly one of --predictions and --kind')
    records = [r for r in load_records(args.data) if r.split == args.split]
    if not records:
        raise ValueError('empty evaluation split')
    if args.predictions:
        artifact = json.loads(Path(args.predictions).read_text())
        if artifact['data_sha256'] != fingerprint(args.data) or artifact['split'] != args.split:
            raise ValueError('prediction data/split identity mismatch')
        predictions = artifact['predictions']
        if args.calibration:
            calibration = json.loads(Path(args.calibration).read_text())
            if (calibration['fit_split'] != 'calibration' or calibration['data_sha256'] != artifact['data_sha256']
                    or calibration['identity'] != artifact['scoring_identity']):
                raise ValueError('calibration identity mismatch')
            for pred in predictions:
                pred['probabilities'] = rescale_probabilities(pred['probabilities'],calibration['temperature'])
    else:
        predictions = []
        for record in records:
            if args.kind == 'uniform':
                values = [1/len(record.options)]*len(record.options)
            else:
                expected = rule_value(record)
                values = [float(type(o.value) is type(expected) and o.value == expected) for o in record.options]
            predictions.append({'id':record.id,'codes':[o.code for o in record.options],'probabilities':values})
    result = {'data_sha256':fingerprint(args.data),'split':args.split,'metrics':evaluate(records,predictions),
              'predictions':predictions,'source':args.predictions or args.kind,
              'calibration':args.calibration,'scope':'Task/track separated. Synthetic policy and measured-evidence reasoning do not establish unknown-outcome prediction.'}
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text())
        if baseline['data_sha256'] != result['data_sha256'] or baseline['split'] != args.split:
            raise ValueError('baseline data/split identity mismatch')
        result['paired_comparison'] = paired_comparison(records,predictions,baseline['predictions'],replicates=args.replicates)
    target = Path(args.out)
    if target.exists():
        raise ValueError('refusing to overwrite evaluation')
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['metrics'],indent=2))


if __name__ == '__main__':
    main()
