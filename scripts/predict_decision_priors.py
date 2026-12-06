#!/usr/bin/env python3
"""Strong chance/control baseline using only semantic label frequencies from train."""
import argparse

from minimol.decision_lora import fingerprint, fit_temperature, load_records, rescale_probabilities
from minimol.evaluation.decision_benchmark import evaluate
from minimol.evaluation.decision_priors import prior_predictions
from minimol.training.decision_workflow import atomic_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',required=True)
p.add_argument('--out',required=True)
p.add_argument('--split',choices=['development','calibration'],default='development')
p.add_argument('--calibrate',action='store_true')
args=p.parse_args()
records=load_records(args.data,required_splits=['train',args.split])
if any(r.split=='test' for r in records):
    raise ValueError('this exploratory prior baseline must not load closed-test labels')
selected=[r for r in records if r.split==args.split]
train=[r for r in records if r.split=='train']
predictions,fit=prior_predictions(train,selected)
if args.calibrate:
    calibration=[r for r in records if r.split=='calibration']
    cal_pred,_=prior_predictions(train,calibration)
    temperature=fit_temperature(calibration,cal_pred)
    for pred in predictions:
        pred['probabilities']=rescale_probabilities(pred['probabilities'],temperature)
    fit.update(temperature=temperature,fit_split='calibration')
atomic_json(args.out,{'data_sha256':fingerprint(args.data),'split':args.split,'predictions':predictions,
    'metrics':evaluate(selected,predictions),'fit':fit,'source':'group-balanced train-only semantic prior'})
