#!/usr/bin/env python3
"""Train-only k-mer logistic baseline on the raw DNA typed benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from minimol.decision_lora import fingerprint, fit_temperature, load_records, rescale_probabilities
from minimol.evaluation.decision_benchmark import evaluate
from minimol.evaluation.decision_priors import value_key
from minimol.training.decision_workflow import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True,help='New artifact directory')
    args=p.parse_args()
    out=Path(args.out)
    if out.exists():
        raise ValueError('baseline output must be a new directory')
    records=load_records(args.data,required_splits=['train','development','calibration'])
    if any(r.track!='sequence_prediction' or r.split=='test' for r in records):
        raise ValueError('raw-sequence train/dev/cal only')
    train=[r for r in records if r.split=='train']
    # Vocabulary/IDF fitted exclusively on unique training DNA, not repeated task rows.
    unique=list(dict.fromkeys(r.state['sequence'] for r in train))
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False)
    vectorizer.fit(unique)
    all_sequences=list(dict.fromkeys(r.state['sequence'] for r in records))
    features=vectorizer.transform(all_sequences)
    indices={s:i for i,s in enumerate(all_sequences)}
    models={}
    for task in sorted({r.task for r in train}):
        subset=[r for r in train if r.task==task]
        target=[value_key(next(o.value for o in r.options if o.code==r.answer)) for r in subset]
        labels=sorted(set(target))
        x=features[[indices[r.state['sequence']] for r in subset]]
        if len(labels)==1:
            models[task]={'constant':labels[0]}
        else:
            model=LogisticRegression(C=1.,solver='lbfgs',max_iter=500,random_state=11)
            model.fit(x,target)
            if max(model.n_iter_)>=500:
                raise ValueError('logistic solver did not converge; do not score an unresolved run')
            models[task]=model
    def predict(split):
        selected=[r for r in records if r.split==split]
        predictions=[]
        for r in selected:
            model=models[r.task]
            if isinstance(model,dict):
                distribution={model['constant']:1.}
            else:
                values=model.predict_proba(features[indices[r.state['sequence']]])[0]
                distribution=dict(zip(model.classes_,values,strict=True))
            values=np.array([distribution.get(value_key(o.value),0.)+1e-8 for o in r.options])
            predictions.append({'id':r.id,'codes':[o.code for o in r.options],
                                'probabilities':(values/values.sum()).tolist()})
        return selected,predictions
    calibration,cal_pred=predict('calibration')
    temperature=fit_temperature(calibration,cal_pred)
    development,predictions=predict('development')
    for row in predictions:
        row['probabilities']=rescale_probabilities(row['probabilities'],temperature)
    out.mkdir(parents=True)
    joblib.dump({'vectorizer':vectorizer,'models':models},out/'local_models.joblib')
    artifact={'data_sha256':fingerprint(args.data),'split':'development','predictions':predictions,
              'metrics':evaluate(development,predictions),'temperature':temperature,'fit_split':'calibration',
              'vocabulary_size':len(vectorizer.vocabulary_),'unique_training_sequences':len(unique),
              'constant_tasks':[k for k,v in models.items() if isinstance(v,dict)],
              'config':{'ngram_range':[3,5],'C':1.,'max_iter':500,'seed':11},
              'source':'train-only TF-IDF k-mer logistic regression','license_status':'LOCAL_USE',
              'scope':'Exploratory development, fixed recipe; no compute/data-matched superiority claim against full-inner-train encoder.'}
    atomic_json(out/'development.json',artifact)
    print(json.dumps({task:value['accuracy'] for task,value in artifact['metrics'].items()},indent=2))


if __name__=='__main__':
    main()
