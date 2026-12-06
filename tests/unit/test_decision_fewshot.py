from types import SimpleNamespace

import pytest
import torch

from minimol.decision_lora import generate_policy_benchmark, load_records, option_probabilities
from minimol.evaluation.decision_fewshot import (
    DemonstrationTokenizer,
    candidate_probabilities,
    select_demonstrations,
)


class Tokenizer:
    eos_token_id = 9

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return [1,2,3]

    def encode(self, text, **kwargs):
        return [4] if text == 'A' else [5,6]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10,4)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask, logits_to_keep=0):
        n = input_ids.shape[1]
        logits = torch.arange(n).reshape(1,n,1)*torch.arange(10).reshape(1,1,10)/7
        return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)


def test_demonstrations_are_train_only_group_safe_and_deterministic(tmp_path):
    path=tmp_path/'data.jsonl'
    generate_policy_benchmark(path,40)
    records=load_records(path)
    query=next(r for r in records if r.split=='development')
    demos=select_demonstrations(records,query,shots=4)
    assert len(demos)==4 and all(r.split=='train' for r in demos)
    assert len({r.group_id for r in demos})==4
    assert all(not set(r.entity_ids)&set(query.entity_ids) for r in demos)
    assert [r.id for r in demos]==[r.id for r in select_demonstrations(records,query,shots=4)]
    t=Tokenizer()
    wrapped=DemonstrationTokenizer(t,demos)
    wrapped.apply_chat_template([{'role':'system','content':'system'},{'role':'user','content':'QUERY_WITHOUT_LABEL'}])
    assert t.messages[-1]['content']=='QUERY_WITHOUT_LABEL'
    assert [m['content'] for m in t.messages if m['role']=='assistant']==[r.answer for r in demos]
    with pytest.raises(ValueError,match='independent train groups'):
        select_demonstrations([query],query,shots=1)


def test_tail_logits_matches_full_multitoken_eos_scoring(tmp_path):
    path=tmp_path/'data.jsonl'
    generate_policy_benchmark(path,40)
    record=load_records(path)[0]
    model=Model().eval()
    tokenizer=Tokenizer()
    full=option_probabilities(model,tokenizer,record,32)
    tail=candidate_probabilities(model,tokenizer,record,max_length=32)
    assert tail==pytest.approx(full,abs=1e-7)
    with pytest.raises(ValueError,match='truncation'):
        candidate_probabilities(model,tokenizer,record,max_length=4)
