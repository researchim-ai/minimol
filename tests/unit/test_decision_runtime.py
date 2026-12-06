import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
import torch

from minimol.decision_lora import generate_policy_benchmark, inference_request, load_records
from minimol.decision_provenance import source_identity
from minimol.decision_runtime import DecisionModel
from minimol.serving.app import create_app


class Tokenizer:
    eos_token_id = 9

    def apply_chat_template(self, messages, **kwargs):
        assert 'answer' not in json.loads(messages[1]['content'])
        return [1,2,3]

    def encode(self, text, **kwargs):
        return [4,5]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10,4)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape,10))


@pytest.fixture
def bundle(tmp_path):
    path=tmp_path/'data.jsonl'
    generate_policy_benchmark(path,40)
    records=load_records(path)
    request=inference_request(records[:3]).model_dump()
    return DecisionModel(Model(),Tokenizer(),identity={'test':'weights'},max_length=32),request


def test_gold_free_multique_stable_and_calibration_rejected(bundle,tmp_path):
    runtime,request=bundle
    result=runtime.predict(request)
    assert [a['question_id'] for a in result['answers']] == [q['question_id'] for q in request['questions']]
    assert all(abs(sum(a['probabilities'])-1)<1e-6 for a in result['answers'])
    artifact=tmp_path/'temperature.json'
    artifact.write_text(json.dumps({'identity':{'test':'other'},'fit_split':'calibration','temperature':1}))
    with pytest.raises(ValueError,match='identity'):
        DecisionModel(Model(),Tokenizer(),identity={'test':'weights'},calibration=artifact)


def test_api_parity_auth_unloaded_and_label_rejection(bundle):
    runtime,request=bundle
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(decision_model=runtime,token='test')),base_url='http://local') as client:
            assert (await client.post('/v1/decision',json=request)).status_code==401
            headers={'Authorization':'Bearer test'}
            response=await client.post('/v1/decision',json=request,headers=headers)
            assert response.status_code==200
            assert response.json()==runtime.predict(request)
            assert (await client.post('/v1/decision',json={**request,'answer':'A'},headers=headers)).status_code==422
            assert (await client.get('/decision',headers=headers)).status_code==200
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),base_url='http://local') as client:
            assert (await client.post('/v1/decision',json=request)).status_code==503
    asyncio.run(check())


def test_local_snapshot_identity_tracks_weights(tmp_path):
    path=tmp_path/'model.safetensors'
    path.write_bytes(b'one')
    before=source_identity(str(tmp_path),None)
    path.write_bytes(b'two')
    assert source_identity(str(tmp_path),None)!=before
