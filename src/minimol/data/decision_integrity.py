"""Independent dataset audit: contradictions, RC leakage and raw-target exposure."""
from __future__ import annotations

from collections import Counter, defaultdict

from minimol.data.sequences import reverse_complement, sequence_hash
from minimol.decision_lora import canonical, load_records


def audit_dataset(path,*,allow_test=False):
    records=load_records(path)
    if not allow_test and any(r.split=='test' for r in records):
        raise ValueError('closed-test labels require an explicit frozen evaluation protocol')
    semantic_labels={}
    contradictions=[]
    raw_identities={}
    rc_leaks=set()
    raw_state_errors=[]
    manual=set()
    templates=defaultdict(lambda:defaultdict(set))
    coverage=defaultdict(Counter)
    for r in records:
        task=r.track+'/'+r.task
        coverage[task][r.split]+=1
        templates[task][r.split].add(r.template_family)
        key=canonical([r.track,r.task,r.group_id,r.state,r.question])
        label=next(o.value for o in r.options if o.code==r.answer)
        identity=canonical({'type':type(label).__name__,'value':label})
        if key in semantic_labels and semantic_labels[key]!=identity:
            contradictions.append(r.id)
        semantic_labels[key]=identity
        if r.track!='sequence_prediction':
            continue
        if r.source!='local_malinois_raw_sequence_v1':
            manual.add(r.source)
            continue
        allowed={'sequence','assays','activity_threshold','evidence_kind'}
        if set(r.state)!=allowed:
            raw_state_errors.append({'id':r.id,'reason':'unexpected/missing raw state fields; possible target exposure'})
            continue
        try:
            digest=sequence_hash(r.state['sequence'])
            reverse=sequence_hash(reverse_complement(r.state['sequence']))
        except ValueError:
            raw_state_errors.append({'id':r.id,'reason':'invalid DNA'})
            continue
        if 'mpra:'+digest not in r.entity_ids:
            raw_state_errors.append({'id':r.id,'reason':'DNA content does not match entity identity'})
        for value in {digest,reverse}:
            if value in raw_identities and raw_identities[value]!=r.split:
                rc_leaks.add(r.id)
            raw_identities[value]=r.split
    overlaps={}
    for task,mapping in templates.items():
        shared=mapping.get('train',set()) & (mapping.get('development',set())|mapping.get('test',set()))
        if shared:
            overlaps[task]=sorted(shared)
    cold=[task for task,counts in coverage.items() if counts.get('development',0) and not counts.get('train',0)]
    failure=bool(contradictions or rc_leaks or raw_state_errors)
    return {'status':'FAIL' if failure else 'REVIEW_REQUIRED' if manual else 'PASS',
            'records':len(records),'groups':len({r.group_id for r in records}),
            'counts':dict(Counter(r.split for r in records)),
            'semantic_label_contradictions':contradictions,'reverse_complement_cross_split_ids':sorted(rc_leaks),
            'raw_state_errors':raw_state_errors,'unregistered_raw_sources_for_review':sorted(manual),
            'template_overlap_train_vs_development_or_test':overlaps,
            'evaluation_tasks_without_train':sorted(cold),
            'scope':'Structural audit, not homology/interval provenance or biological/annotation correctness proof'}
