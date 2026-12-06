#!/usr/bin/env python3
"""Calibrated TinyScreen baseline on the raw-DNA typed decision benchmark."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from minimol.data.sequences import one_hot_sequence
from minimol.decision_lora import fingerprint, load_records
from minimol.evaluation.decision_benchmark import evaluate
from minimol.evaluation.sequence_decisions import probabilities
from minimol.models.tiny_screen import TinyScreen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--run-summary',required=True)
    p.add_argument('--benchmark',required=True,help='raw-sequence benchmark directory')
    p.add_argument('--out',required=True)
    p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args()
    if args.batch_size<1:
        raise ValueError('batch size must be positive')
    target=Path(args.out)
    if target.exists():
        raise ValueError('refusing to overwrite encoder evaluation')
    directory=Path(args.benchmark)
    manifest=json.loads((directory/'manifest.json').read_text())
    summary=json.loads(Path(args.run_summary).read_text())
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    metadata=checkpoint['metadata']
    if (manifest['version']!='minimol_raw_sequence_v1' or summary['data_sha256']!=manifest['source_sha256']
            or metadata['split_source']!='malinois_inner_v2' or summary['split_version']!='malinois_inner_v2'):
        raise ValueError('encoder training and benchmark source/split provenance mismatch')
    matching=[r for r in summary['recipes'] if r['recipe']==metadata['recipe'] and r['seed']==metadata['seed']]
    if len(matching)!=1 or matching[0]['param_count']!=metadata['param_count']:
        raise ValueError('checkpoint recipe/seed/count does not match declared training run')
    records=load_records(directory/'train_dev_cal.jsonl',required_splits=['calibration','development'])
    if any(r.split=='test' or r.track!='sequence_prediction' for r in records):
        raise ValueError('unexpected test or non-sequence records')
    model=TinyScreen(metadata['recipe'],n_assays=metadata['n_assays']).eval()
    model.load_state_dict(checkpoint['model_state'])
    if model.scale_head is None:
        raise ValueError('this baseline requires an explicit learned scale head')
    selected=[r for r in records if r.split in {'calibration','development'}]
    sequences=list(dict.fromkeys(r.state['sequence'] for r in selected))
    outputs={}
    with torch.inference_mode():
        for start in range(0,len(sequences),args.batch_size):
            batch=sequences[start:start+args.batch_size]
            length=max(map(len,batch))
            x=torch.zeros(len(batch),5,length)
            mask=torch.zeros(len(batch),length,dtype=torch.bool)
            for i,sequence in enumerate(batch):
                x[i,:,:len(sequence)]=one_hot_sequence(sequence)
                mask[i,:len(sequence)]=True
            mu,scale=model(x,mask)
            for sequence,m,s in zip(batch,mu.numpy(),scale.numpy(),strict=True):
                outputs[sequence]=(m,s)
    assays=metadata['assay_names']
    cal=[r for r in records if r.split=='calibration']
    def loss(t):
        return sum(-math.log(max(probabilities(r,*outputs[r.state['sequence']],assays,t)
                                [[o.code for o in r.options].index(r.answer)],1e-12)) for r in cal)/len(cal)
    temperature=min(np.exp(np.linspace(-2,2,81)),key=loss)
    evaluation=[r for r in records if r.split=='development']
    predictions=[{'id':r.id,'codes':[o.code for o in r.options],
                  'probabilities':probabilities(r,*outputs[r.state['sequence']],assays,temperature)} for r in evaluation]
    result={'data_sha256':fingerprint(directory/'train_dev_cal.jsonl'),'split':'development',
            'checkpoint_sha256':fingerprint(args.checkpoint),'summary_sha256':fingerprint(args.run_summary),
            'recipe':metadata['recipe'],'param_count':metadata['param_count'],'temperature':float(temperature),
            'fit_split':'calibration','fit_n':len(cal),'predictions':predictions,'metrics':evaluate(evaluation,predictions),
            'scope':'Existing TinyScreen baseline trained on larger inner_train; not compute-matched to the small LM pilot or independent test.'}
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['metrics'],indent=2))


if __name__=='__main__':
    main()
