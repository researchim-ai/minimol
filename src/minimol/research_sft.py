"""Local, bounded completion-only LoRA training for measured research chat tasks."""
import argparse
import gc
import json
import math
import time
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from minimol.decision_lora import CompletionCollator
from minimol.hub.assembly import load_assembly
from minimol.hub.core import cache_destination, digest, environment, read_json, write_json
from minimol.research_data import (
    example,
    metadata,
    read_lines,
    selected_rows,
    training_rows,
    write_lines,
)
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def inventory(path):
    root = Path(path).resolve()
    names = {'config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
             'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'vocab.txt', 'merges.txt',
             'tokenizer.model', 'sentencepiece.bpe.model', 'chat_template.jinja', 'model.safetensors.index.json'}
    files = sorted(p for p in root.iterdir() if p.is_file() and (p.name in names or p.suffix in {'.safetensors', '.tiktoken'}))
    if not (root/'config.json').is_file() or not any(p.suffix == '.safetensors' for p in files):
        raise ValueError('local native model config and safetensors weights required')
    return {p.name: sha256_file(p) for p in files}


def lock_base(path, out, *, model_id, license, license_evidence, reviewed_on, revision=None):
    if any(not isinstance(s, str) or not s.strip() or s.lower() in {'unknown', 'unverified'}
           for s in [model_id, license, license_evidence, reviewed_on]):
        raise ValueError('explicit model identity and reviewed terms/evidence required')
    if revision is not None and (len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision)):
        raise ValueError('revision must be an immutable40character commit')
    root = Path(path).resolve()
    value = dict(schema='minimol_local_causal_base_v1', path=str(root), model_id=model_id, revision=revision,
                 license=license, license_evidence=license_evidence, reviewed_on=reviewed_on, files=inventory(root),
                 trust_remote_code=False, network_downloads=False, rights='LOCAL_USE; model terms do not override training-data terms')
    value['identity'] = digest(value)
    out = cache_destination(out, 'artifacts')
    write_json(out, value)
    return value


def base_lock(path):
    value = read_json(path)
    payload = {k: v for k, v in value.items() if k != 'identity'}
    if value.get('schema') != 'minimol_local_causal_base_v1' or digest(payload) != value.get('identity'):
        raise ValueError('base lock identity changed')
    if value['files'] != inventory(value['path']):
        raise ValueError('base weights/config/tokenizer changed')
    return value


class SFTConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['minimol_research_sft_v1'] = 'minimol_research_sft_v1'
    export: str
    base_lock: str
    device: Literal['cpu', 'cuda:0'] = 'cpu'
    seed: Literal[11] = 11
    max_examples: int = Field(default=32, ge=1, le=50000)
    max_length: int = Field(default=1024, ge=16, le=4096)
    max_steps: int = Field(default=20, ge=1, le=1000)
    max_seconds: int = Field(default=60, gt=0, le=300)
    batch_size: int = Field(default=1, ge=1, le=16)
    accumulation: int = Field(default=1, ge=1, le=16)
    learning_rate: float = Field(default=1e-4, gt=0, le=.01)
    rank: int = Field(default=4, ge=1, le=64)
    target_modules: list[str] = Field(default_factory=lambda: ['q_proj', 'v_proj'], min_length=1)
    max_base_parameters: int = Field(default=1000000000, ge=1, le=3000000000)


def encode(tokenizer, row, max_length):
    messages = row['messages']
    if [m['role'] for m in messages] != ['system', 'user', 'assistant']:
        raise ValueError('one explicit training completion required')
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
    if not prefix or full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('chat template does not provide an exact nonempty completion prefix')
    if len(full) > max_length:
        raise ValueError(f'example {row["id"]} exceeds max_length; silent truncation is forbidden')
    return dict(input_ids=full, attention_mask=[1]*len(full), labels=[-100]*len(prefix)+full[len(prefix):])


def tokenizer_for(lock):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(lock['path'], local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError('native documented chat template and EOS required')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    return tokenizer


def verified_train(export_path, limit):
    root, manifest, bundle, dataset, task = metadata(workspace_path(export_path, 'artifacts'))
    _, assembly = load_assembly(workspace_path(dataset.assembly, 'data/processed'))
    if assembly['identity'] != dataset.assembly_identity:
        raise ValueError('training source assembly changed')
    source = selected_rows(dataset, 'train', manifest['limits']['train'])
    expected = (example(row, dataset, task, 'train')[0] for _, row in source.iterrows())
    retained = []
    count = 0
    for row, original in zip_longest(training_rows(root), expected):
        if row != original:
            raise ValueError('SFT targets/prompts differ from measured TRAIN source')
        count += 1
        if len(retained) < limit:
            retained.append(row)
    if not retained or count != manifest['splits']['train']['rows']:
        raise ValueError('nonempty hash-pinned training export required')
    return retained, manifest, bundle


def preflight(config_path):
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    config = SFTConfig.model_validate(read_json(config_path))
    lock = base_lock(workspace_path(config.base_lock, 'artifacts'))
    if config.device == 'cuda:0' and not torch.cuda.is_available():
        raise ValueError('explicit CUDA device unavailable; CPU runner hides GPUs')
    model_config = AutoConfig.from_pretrained(lock['path'], local_files_only=True, trust_remote_code=False)
    if getattr(model_config, 'is_encoder_decoder', False):
        raise ValueError('v1 requires native decoder-only causal LM')
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(model_config, trust_remote_code=False)
    modules = [name for name, _ in skeleton.named_modules()]
    if any(not target or not any(name == target or name.endswith('.'+target) for name in modules) for target in config.target_modules):
        raise ValueError('requested LoRA projections absent from native architecture')
    del skeleton
    context = getattr(model_config, 'max_position_embeddings', getattr(model_config, 'n_positions', config.max_length))
    tokenizer = tokenizer_for(lock)
    rows, manifest, bundle = verified_train(config.export, config.max_examples)
    encoded = [encode(tokenizer, row, min(config.max_length, context)) for row in rows]
    elements = 0
    for name in lock['files']:
        if name.endswith('.safetensors'):
            with safe_open(str(Path(lock['path'])/name), framework='pt', device='cpu') as handle:
                elements += sum(math.prod(handle.get_slice(k).get_shape()) for k in handle.keys())
    if elements > config.max_base_parameters:
        raise ValueError('stored model elements exceed explicit parameter budget')
    receipt = dict(schema='minimol_sft_preflight_v1', status='PREFLIGHT_PASSED', config=config.model_dump(),
                   config_identity=digest(config.model_dump()), base_identity=lock['identity'], export_identity=manifest['identity'],
                   bundle_identity=bundle['identity'], training_examples=len(rows), source_train_rows=manifest['splits']['train']['source_rows'],
                   input_lengths=[len(x['input_ids']) for x in encoded], answer_tokens=[sum(v != -100 for v in x['labels']) for x in encoded],
                   stored_weight_elements=elements, base_float32_bytes_lower_bound=elements*4,
                   memory_scope='weights lower bound, not peak training memory or GPU reservation',
                   validation_targets_read=False, validation_used_for_fit_or_selection=False, test_labels_read=False,
                   source_rights=manifest['rights'], base_license=lock['license'],
                   runtime_versions={name: version(name) for name in ['torch', 'transformers', 'peft', 'accelerate', 'safetensors']})
    return config, lock, tokenizer, encoded, receipt


def load_model(lock, device):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(lock['path'], local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, dtype=torch.float32, attn_implementation='eager').to(device)


def dependencies():
    return {name: sha256_file(Path(__file__).with_name(name)) for name in ['research_data.py', 'research_specs.py', 'decision_lora.py']}


def train(config_path, out):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.set_num_threads(2)
    torch.manual_seed(11)
    config, lock, tokenizer, encoded, checked = preflight(config_path)
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'preflight.json', checked)
    write_json(out/'config.json', config.model_dump())
    model = load_model(lock, config.device)
    base_parameters = sum(p.numel() for p in model.parameters())
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=config.rank, lora_alpha=2*config.rank,
                                           lora_dropout=.05, target_modules=config.target_modules, bias='none'))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any('lora_' not in name for name in trainable):
        raise ValueError('only LoRA parameters may be optimized')
    initial = {name: p.detach().cpu().clone() for name, p in trainable.items()}
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=config.learning_rate, weight_decay=.01)
    collate = CompletionCollator(tokenizer.pad_token_id)
    probe = {k: v.to(config.device) for k, v in collate(encoded[:1]).items()}
    model.eval()
    with torch.no_grad():
        initial_loss = float(model(**probe).loss)
    rng = np.random.default_rng(config.seed)
    history = []
    started = time.monotonic()
    for step in range(config.max_steps):
        if time.monotonic()-started >= config.max_seconds:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(config.accumulation):
            indices = rng.choice(len(encoded), config.batch_size, replace=len(encoded) < config.batch_size)
            batch = {k: v.to(config.device) for k, v in collate([encoded[int(i)] for i in indices]).items()}
            loss = model(**batch).loss/config.accumulation
            if not torch.isfinite(loss):
                raise ValueError('nonfinite SFT loss')
            loss.backward()
            losses.append(float(loss.detach())*config.accumulation)
        norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.)
        if not torch.isfinite(norm):
            raise ValueError('nonfinite adapter gradient')
        optimizer.step()
        history.append(dict(step=step+1, loss=float(np.mean(losses)), seconds=time.monotonic()-started))
    if not history or all(torch.equal(initial[n], p.detach().cpu()) for n, p in trainable.items()):
        raise ValueError('no adapter update completed')
    model.eval()
    with torch.no_grad():
        final = model(**probe)
        final_loss = float(final.loss)
        expected = final.logits[0, -1].float().cpu().numpy().copy()
    model.save_pretrained(out/'adapter', safe_serialization=True)
    np.savez(out/'reload_probe.npz', input_ids=probe['input_ids'].cpu().numpy(),
             attention_mask=probe['attention_mask'].cpu().numpy(), logits=expected)
    write_json(out/'history.json', history)
    if base_lock(config.base_lock)['identity'] != lock['identity']:
        raise ValueError('base changed during adapter fit')
    report = dict(schema='minimol_research_sft_run_v1', status='COMPLETED_STEP_BUDGET' if len(history) == config.max_steps else 'INCOMPLETE_WALLTIME',
                  config_identity=checked['config_identity'], base_identity=lock['identity'], export_identity=checked['export_identity'],
                  steps=len(history), requested_steps=config.max_steps, training_seconds=time.monotonic()-started,
                  training_examples=len(encoded), train_probe_nll_before=initial_loss, train_probe_nll_after=final_loss,
                  base_parameters=base_parameters, trainable_parameters=sum(p.numel() for p in trainable.values()),
                  total_parameters=sum(p.numel() for p in model.parameters()), base_files_unchanged=True,
                  base_lock_path=str(workspace_path(config.base_lock, 'artifacts')), base_lock_sha256=sha256_file(config.base_lock),
                  device=config.device, resumable=False, validation_used_for_fit_or_selection=False, test_labels_read=False,
                  base_license=lock['license'], source_rights=checked['source_rights'], publication=False,
                  code_sha256=sha256_file(__file__), dependencies=dependencies(), environment=environment() | checked['runtime_versions'],
                  files={str(p.relative_to(out)): sha256_file(p) for p in out.rglob('*') if p.is_file()},
                  scope='bounded SFT pipeline; train NLL is not biological quality, numeric validity, calibration or independent test evidence')
    write_json(out/'report.json', report)
    # Release the trained model before allocating a second copy for native reload.
    del final, model, optimizer, trainable, probe, initial
    gc.collect()
    return report


def runtime(run):
    import torch
    from peft import PeftModel
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if report.get('schema') != 'minimol_research_sft_run_v1' or report['code_sha256'] != sha256_file(__file__) or report['dependencies'] != dependencies():
        raise ValueError('SFT runtime/dependencies changed')
    for name, sha in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != sha:
            raise ValueError('SFT run files changed')
    if sha256_file(report['base_lock_path']) != report['base_lock_sha256']:
        raise ValueError('SFT base lock changed')
    config = SFTConfig.model_validate(read_json(root/'config.json'))
    lock = base_lock(report['base_lock_path'])
    if lock['identity'] != report['base_identity'] or digest(config.model_dump()) != report['config_identity']:
        raise ValueError('SFT config/base identity mismatch')
    if config.device == 'cuda:0' and not torch.cuda.is_available():
        raise ValueError('saved CUDA configuration unavailable')
    tokenizer = tokenizer_for(lock)
    model = PeftModel.from_pretrained(load_model(lock, config.device), root/'adapter', local_files_only=True)
    model.eval()
    return model, tokenizer, config, report


def verify(run):
    import torch
    torch.set_num_threads(2)
    model, _, config, report = runtime(run)
    with np.load(Path(run)/'reload_probe.npz', allow_pickle=False) as probe:
        inputs = {k: torch.tensor(probe[k], device=config.device) for k in ['input_ids', 'attention_mask']}
        with torch.no_grad():
            actual = model(**inputs).logits[0, -1].float().cpu().numpy()
        difference = float(np.max(np.abs(actual-probe['logits'])))
        if not np.allclose(actual, probe['logits'], atol=1e-5, rtol=1e-5):
            raise ValueError('adapter native reload mismatch')
    return dict(status='VERIFIED_NATIVE_SFT_RELOAD', maximum_probe_difference=difference, steps=report['steps'])


def generate(run, out, *, variant='adapter', max_rows=8, max_new_tokens=16, seconds=60):
    import torch
    if variant not in {'base', 'adapter'} or type(max_rows) is not int or not 1 <= max_rows <= 128 or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 128 or not 0 < seconds <= 300:
        raise ValueError('bounded generation:base/adapter,1..128rows/tokens,0..300seconds')
    torch.set_num_threads(2)
    model, tokenizer, config, report = runtime(run)
    root, manifest, _, _, _ = metadata(config.export)
    if manifest['identity'] != report['export_identity'] or sha256_file(root/'validation_prompts.jsonl') != manifest['files']['validation_prompts.jsonl']:
        raise ValueError('public evaluation prompts/export changed')
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    predictions = []
    started = time.monotonic()
    # Only public prompts are opened. Gold/private outcomes are used by the separate scorer.
    for row in read_lines(root/'validation_prompts.jsonl'):
        if len(predictions) >= max_rows or time.monotonic()-started >= seconds:
            break
        if row['split'] != 'validation' or [m['role'] for m in row['messages']] != ['system', 'user']:
            raise ValueError('generation accepts public validation prompts only')
        ids = tokenizer.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        context = getattr(model.config, 'max_position_embeddings', getattr(model.config, 'n_positions', config.max_length))
        if len(ids)+max_new_tokens > min(config.max_length, context):
            raise ValueError('generation exceeds configured context; truncation forbidden')
        batch = torch.tensor([ids], device=config.device)
        if variant == 'base':
            with model.disable_adapter(), torch.inference_mode():
                output = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch), max_new_tokens=max_new_tokens,
                                        do_sample=False, pad_token_id=tokenizer.pad_token_id)
        else:
            with torch.inference_mode():
                output = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch), max_new_tokens=max_new_tokens,
                                        do_sample=False, pad_token_id=tokenizer.pad_token_id)
        predictions.append(dict(id=row['id'], response=tokenizer.decode(output[0, len(ids):], skip_special_tokens=True)))
    write_lines(out/'predictions.jsonl', predictions)
    receipt = dict(schema='minimol_sft_generation_v1', variant=variant, rows=len(predictions),
                   requested_rows=max_rows, export_validation_rows=manifest['splits']['validation']['rows'],
                   complete_validation=len(predictions) == manifest['splits']['validation']['rows'],
                   run=str(Path(run).resolve()), run_report_sha256=sha256_file(Path(run)/'report.json'),
                   export_identity=manifest['identity'], max_new_tokens=max_new_tokens, generation_seconds=time.monotonic()-started,
                   gold_targets_read=False, test_labels_read=False, prediction_sha256=sha256_file(out/'predictions.jsonl'),
                   scope='greedy numeric task generation; separate strict scorer required; no retry or repair')
    write_json(out/'report.json', receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    lock = sub.add_parser('lock-base')
    lock.add_argument('model')
    for flag in ['model-id', 'license', 'license-evidence', 'reviewed-on', 'out']:
        lock.add_argument('--'+flag, required=True)
    lock.add_argument('--revision')
    check = sub.add_parser('preflight')
    check.add_argument('config')
    fit = sub.add_parser('train')
    fit.add_argument('config')
    fit.add_argument('--out', required=True)
    verify_parser = sub.add_parser('verify')
    verify_parser.add_argument('run')
    predict = sub.add_parser('generate')
    predict.add_argument('run')
    predict.add_argument('--out', required=True)
    predict.add_argument('--variant', choices=['adapter', 'base'], default='adapter')
    predict.add_argument('--max-rows', type=int, default=8)
    predict.add_argument('--max-new-tokens', type=int, default=16)
    predict.add_argument('--seconds', type=int, default=60)
    args = parser.parse_args(argv)
    try:
        if args.command == 'lock-base':
            result = lock_base(args.model, args.out, model_id=args.model_id, license=args.license,
                               license_evidence=args.license_evidence, reviewed_on=args.reviewed_on, revision=args.revision)
        elif args.command == 'preflight':
            result = preflight(args.config)[-1]
        elif args.command == 'train':
            result = train(args.config, args.out)
        elif args.command == 'verify':
            result = verify(args.run)
        else:
            result = generate(args.run, args.out, variant=args.variant, max_rows=args.max_rows,
                               max_new_tokens=args.max_new_tokens, seconds=args.seconds)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(args.command == 'train' and result['status'] != 'COMPLETED_STEP_BUDGET')
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.exit(2, f'research-sft: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
