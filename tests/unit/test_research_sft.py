import json

import pandas as pd
import pytest
from test_research_specs import assembly_factory as assembly_factory

from minimol.decision_lora import CompletionCollator
from minimol.hub.core import digest, read_json, write_json
from minimol.research_data import export, read_lines, write_lines
from minimol.research_sft import (
    base_lock,
    encode,
    generate,
    lock_base,
    preflight,
    train,
    verified_train,
    verify,
)
from minimol.research_specs import build
from minimol.tracking import sha256_file


@pytest.fixture
def setup(assembly_factory, tmp_path):
    pytest.importorskip('peft')
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    source = assembly_factory()
    contract, data = tmp_path/'artifacts/contract', tmp_path/'artifacts/data'
    build(source, contract)
    export(contract/'bundle.json', data)
    vocab = {token: i for i, token in enumerate(['<unk>', '<eos>', '<pad>', '<bos>', 'system', 'user', 'assistant',
                                               'prediction', '0', '1', '.', ':', '{', '}', '"'])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>', eos_token='<eos>',
                                        pad_token='<pad>', bos_token='<bos>')
    tokenizer.chat_template = "{% for message in messages %}{{ '<bos>' + message['role'] + '\\n' + message['content'] + '<eos>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<bos>assistant\\n' }}{% endif %}"
    base = tmp_path/'artifacts/base'
    base.mkdir(parents=True)
    tokenizer.save_pretrained(base)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                            max_position_embeddings=512, eos_token_id=1, pad_token_id=2, bos_token_id=3))
    model.save_pretrained(base, safe_serialization=True)
    lock = tmp_path/'artifacts/base_lock.json'
    lock_base(base, lock, model_id='minimol/unit-random-qwen2', license='unit-test original random weights',
              license_evidence='generated test fixture, no pretrained weights', reviewed_on='2026-12-02')
    config = tmp_path/'artifacts/config.json'
    write_json(config, dict(export=str(data), base_lock=str(lock), max_length=512, max_examples=4,
                            max_steps=3, max_seconds=20, rank=2, learning_rate=.001))
    return tmp_path, data, base, lock, config


def test_completion_mask_and_padding_never_train_on_user_tokens(setup):
    from minimol.research_data import training_rows
    _, data, _, _, config = setup
    _, _, tokenizer, encoded, receipt = preflight(config)
    row = next(training_rows(data))
    batch = encode(tokenizer, row, 512)
    n = sum(v == -100 for v in batch['labels'])
    assert 0 < n < len(batch['labels']) and batch['labels'][n:] == batch['input_ids'][n:]
    assert all(v == -100 for v in batch['labels'][:n])
    shorter = {k: v[:-1] for k, v in encoded[0].items()}
    padded = CompletionCollator(tokenizer.pad_token_id)([encoded[0], shorter])
    assert padded['labels'][1, -1].item() == -100 and padded['attention_mask'][1, -1].item() == 0
    assert receipt['validation_targets_read'] is False
    with pytest.raises(ValueError, match='truncation'):
        encode(tokenizer, row, len(batch['input_ids'])-1)


def test_chat_template_prefix_must_match_exactly():
    class BadTemplate:
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            return [1, 2] if add_generation_prompt else [9, 2, 3]
    row = dict(id='fixture', messages=[dict(role=r, content='x') for r in ['system', 'user', 'assistant']])
    with pytest.raises(ValueError, match='exact nonempty completion prefix'):
        encode(BadTemplate(), row, 100)


def test_preflight_rejects_projection_and_parameter_budget(setup):
    root, _, _, _, config = setup
    payload = read_json(config)
    payload['target_modules'] = ['absent_projection']
    wrong = root/'artifacts/wrong.json'
    write_json(wrong, payload)
    with pytest.raises(ValueError, match='projections absent'):
        preflight(wrong)
    payload.pop('target_modules')
    payload['max_base_parameters'] = 1
    write_json(wrong, payload)
    with pytest.raises(ValueError, match='parameter budget'):
        preflight(wrong)


def test_same_sft_preflight_accepts_directional_rna_regression(setup, assembly_factory):
    root, _, _, _, config = setup
    source = assembly_factory('rna', rna=True)
    contract, data = root/'artifacts/rna_contract', root/'artifacts/rna_data'
    build(source, contract)
    export(contract/'bundle.json', data)
    payload = read_json(config)
    payload['export'] = str(data)
    rna_config = root/'artifacts/rna_config.json'
    write_json(rna_config, payload)
    _, _, _, encoded, receipt = preflight(rna_config)
    assert read_json(data/'manifest.json')['modality'] == 'rna'
    assert receipt['training_examples'] == 4 and all(any(y != -100 for y in row['labels']) for row in encoded)


def test_training_replays_measured_source_instead_of_trusting_rehashed_targets(setup):
    _, data, _, _, _ = setup
    rows = list(read_lines(data/'train.jsonl'))
    rows[0]['messages'][-1]['content'] = json.dumps(dict(prediction=123.))
    write_lines(data/'train.jsonl', rows)
    manifest = read_json(data/'manifest.json')
    manifest.pop('identity')
    manifest['files']['train.jsonl'] = sha256_file(data/'train.jsonl')
    manifest['identity'] = digest(manifest)
    write_json(data/'manifest.json', manifest)
    with pytest.raises(ValueError, match='measured TRAIN'):
        verified_train(data, 4)


def test_native_lora_roundtrip_and_public_only_generation(setup, monkeypatch):
    root, data, base, lock, config = setup
    before = sha256_file(base/'model.safetensors')
    original = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert path.name == 'train.parquet', 'SFT must not parse validation/test labels'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    out = root/'artifacts/run'
    report = train(config, out)
    assert report['steps'] == 3 and report['status'] == 'COMPLETED_STEP_BUDGET'
    assert 0 < report['trainable_parameters'] < report['base_parameters']
    assert report['total_parameters'] == report['base_parameters']+report['trainable_parameters']
    assert report['base_files_unchanged'] and before == sha256_file(base/'model.safetensors')
    assert verify(out)['maximum_probe_difference'] < 1e-5
    from minimol import research_sft
    original_lines = research_sft.read_lines
    def public_only(path):
        assert path.name != 'validation_answers.jsonl'
        return original_lines(path)
    monkeypatch.setattr(research_sft, 'read_lines', public_only)
    result = generate(out, root/'artifacts/generated', max_rows=4, max_new_tokens=2)
    assert result['rows'] == 4 and result['gold_targets_read'] is False
    assert {r['id'] for r in read_lines(root/'artifacts/generated/predictions.jsonl')} == {r['id'] for r in read_lines(data/'validation_prompts.jsonl')}
    (out/'adapter/adapter_config.json').write_text('{}')
    with pytest.raises(ValueError, match='files changed'):
        verify(out)
    (base/'config.json').write_text('{}')
    with pytest.raises(ValueError, match='base weights/config/tokenizer changed'):
        base_lock(lock)
