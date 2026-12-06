from minimol.data.decision_integrity import audit_dataset
from minimol.data.sequences import reverse_complement, sequence_hash
from minimol.decision_lora import canonical, generate_policy_benchmark, load_records


def test_conflicting_semantic_gold_is_not_hidden_by_different_codes(tmp_path):
    p=tmp_path/'data.jsonl'
    generate_policy_benchmark(p,40)
    rows=[r for r in load_records(p) if r.split!='test']
    p.write_text(''.join(canonical(r.model_dump())+'\n' for r in rows))
    original=rows[0]
    wrong=next(o.code for o in original.options if o.code!=original.answer)
    conflict=original.model_copy(update={'id':original.id+':conflict','answer':wrong})
    with p.open('a') as handle:
        handle.write(canonical(conflict.model_dump())+'\n')
    result=audit_dataset(p)
    assert result['status']=='FAIL'
    assert result['semantic_label_contradictions']==[conflict.id]


def test_raw_state_exposure_and_rc_leakage_are_detected(tmp_path):
    p=tmp_path/'raw.jsonl'
    generate_policy_benchmark(p,40)
    template=next(r for r in load_records(p) if r.kind=='boolean')
    sequence='A'*199+'C'
    def record(index,split,seq):
        return template.model_copy(update={'id':str(index),'group_id':str(index),'entity_ids':['mpra:'+sequence_hash(seq)],
            'split':split,'track':'sequence_prediction','source':'local_malinois_raw_sequence_v1',
            'state':{'sequence':seq,'assays':['K562'],'activity_threshold':.75,'evidence_kind':'raw DNA'}})
    first=record(1,'train',sequence)
    second=record(2,'development',reverse_complement(sequence))
    p.write_text(canonical(first.model_dump())+'\n'+canonical(second.model_dump())+'\n')
    assert audit_dataset(p)['reverse_complement_cross_split_ids']==['2']
    second.state['observed_target']=1.5
    p.write_text(canonical(first.model_dump())+'\n'+canonical(second.model_dump())+'\n')
    assert audit_dataset(p)['raw_state_errors']
