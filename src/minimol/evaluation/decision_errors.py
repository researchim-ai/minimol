"""Semantic confusion, answer-code bias, and confident-error diagnostics."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from minimol.decision_lora import score_predictions


def diagnose(records,predictions,*,confidence_cutoff=.9,max_examples=10):
    score_predictions(records,predictions)
    if not 0<=confidence_cutoff<=1 or max_examples<0:
        raise ValueError('invalid diagnostic limits')
    lookup={p['id']:p for p in predictions}
    tasks=defaultdict(list)
    for r in records:
        p=lookup[r.id]['probabilities']
        chosen=max(range(len(p)),key=p.__getitem__)
        gold=[o.code for o in r.options].index(r.answer)
        value,expected=r.options[chosen].value,r.options[gold].value
        tasks[r.track+'/'+r.task].append((r,p,chosen,gold,value,expected))
    result={}
    for task,rows in tasks.items():
        selected_codes=Counter()
        gold_codes=Counter()
        positions=Counter()
        confusion=Counter()
        cases=defaultdict(list)
        confident_wrong=[]
        entropy=[]
        semantic_gold=[]
        semantic_pred=[]
        true_probabilities=[]
        boolean_gold=[]
        for r,p,chosen,gold,value,expected in rows:
            semantic_gold.append(f'{type(expected).__name__}:{expected}')
            semantic_pred.append(f'{type(value).__name__}:{value}')
            if r.kind=='boolean':
                true_index=next(i for i,o in enumerate(r.options) if type(o.value) is bool and o.value)
                true_probabilities.append(p[true_index])
                boolean_gold.append(bool(expected))
            selected_codes[r.options[chosen].code]+=1
            gold_codes[r.answer]+=1
            positions[str(chosen)]+=1
            confusion[f'{type(expected).__name__}:{expected} -> {type(value).__name__}:{value}']+=1
            for tag in r.case_tags:
                cases[tag].append((r.group_id,chosen==gold))
            entropy.append(-sum(v*math.log(v) for v in p if v>0)/math.log(len(p)))
            if chosen!=gold and max(p)>=confidence_cutoff:
                confident_wrong.append({'id':r.id,'group_id':r.group_id,'expected':expected,
                                        'selected':value,'confidence':max(p)})
        gold_counts=Counter(semantic_gold)
        predicted_counts=Counter(semantic_pred)
        true_positive=Counter(g for g,pred in zip(semantic_gold,semantic_pred,strict=True) if g==pred)
        recalls=[true_positive[label]/count for label,count in gold_counts.items()]
        labels=set(gold_counts)|set(predicted_counts)
        macro_f1=sum(2*true_positive[label]/(gold_counts[label]+predicted_counts[label]) for label in labels)/len(labels)
        binary={}
        if boolean_gold:
            from sklearn.metrics import average_precision_score, roc_auc_score
            both=len(set(boolean_gold))==2
            binary={'positive_prevalence':sum(boolean_gold)/len(boolean_gold),
                    'roc_auc':float(roc_auc_score(boolean_gold,true_probabilities)) if both else None,
                    'average_precision':float(average_precision_score(boolean_gold,true_probabilities)) if both else None,
                    'binary_brier':sum((p-y)**2 for p,y in zip(true_probabilities,boolean_gold,strict=True))/len(boolean_gold)}
        result[task]={'n':len(rows),'balanced_accuracy':sum(recalls)/len(recalls),
                      'macro_f1':macro_f1,'semantic_class_support':dict(gold_counts),'binary':binary,'predicted_codes':dict(selected_codes),'gold_codes':dict(gold_codes),
                      'predicted_option_positions':dict(positions),'semantic_confusion':dict(confusion),
                      'mean_normalized_entropy':sum(entropy)/len(entropy),
                      'confident_error_count':len(confident_wrong),'confidence_cutoff':confidence_cutoff,
                      'confident_error_examples':sorted(confident_wrong,key=lambda x:-x['confidence'])[:max_examples],
                      'case_accuracy':{name:{'n':len(values),'groups':len({g for g,_ in values}),
                                             'accuracy':sum(v for _,v in values)/len(values)} for name,values in cases.items()}}
    return result
