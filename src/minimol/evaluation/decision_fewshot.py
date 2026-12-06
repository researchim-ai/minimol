"""Train-only in-context baselines with exact finite-answer likelihood scoring."""
from __future__ import annotations

import hashlib
import inspect

from minimol.decision_lora import canonical, encode_completion, messages


def select_demonstrations(records, query, *, shots=4, seed=11):
    if shots < 0:
        raise ValueError('shots must be nonnegative')
    candidates = [r for r in records if r.split == 'train' and r.group_id != query.group_id
                  and not set(r.entity_ids).intersection(query.entity_ids)
                  and r.track == query.track and r.task == query.task]
    candidates.sort(key=lambda r: hashlib.sha256(f'{seed}:{r.id}'.encode()).hexdigest())
    picked, groups, gold_values = [], set(), set()
    # Cover semantic labels first, not merely the A/B/C verbalizer positions.
    for diverse in (True, False):
        for record in candidates:
            if len(picked) >= shots:
                return picked
            value = next(o.value for o in record.options if o.code == record.answer)
            key = canonical({'type': type(value).__name__, 'value': value})
            if record.group_id in groups or (diverse and key in gold_values):
                continue
            groups.add(record.group_id)
            gold_values.add(key)
            picked.append(record)
    if len(picked) < shots:
        raise ValueError('insufficient independent train groups for requested few-shot baseline')
    return picked


class DemonstrationTokenizer:
    def __init__(self, tokenizer, demonstrations):
        self.tokenizer = tokenizer
        self.demonstrations = demonstrations
        self.eos_token_id = tokenizer.eos_token_id

    def encode(self, *args, **kwargs):
        return self.tokenizer.encode(*args, **kwargs)

    def apply_chat_template(self, target_messages, **kwargs):
        conversation = [target_messages[0]]
        for example in self.demonstrations:
            conversation.append(messages(example)[1])
            conversation.append({'role': 'assistant', 'content': example.answer})
        conversation.extend(target_messages[1:])
        return self.tokenizer.apply_chat_template(conversation, **kwargs)


def candidate_probabilities(model, tokenizer, record, *, max_length, temperature=1.):
    """Use tail logits when supported, avoiding prompt-length x vocabulary allocation."""
    import math

    import torch
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    tail_supported = 'logits_to_keep' in inspect.signature(base.forward).parameters
    device = model.get_input_embeddings().weight.device
    scores = []
    with torch.inference_mode():
        for option in record.options:
            row = encode_completion(tokenizer, record, option.code, max_length)
            inputs = torch.tensor([row['input_ids']], device=device)
            labels = torch.tensor([row['labels']], device=device)
            kwargs = {'input_ids': inputs, 'attention_mask': torch.ones_like(inputs)}
            keep = int((labels != -100).sum()) + 1
            if tail_supported:
                kwargs['logits_to_keep'] = keep
            logits = model(**kwargs).logits
            target = labels[:, -logits.shape[1]+1:]
            selected = target != -100
            logp = logits[:, :-1].float().log_softmax(-1)
            values = logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            scores.append(values[selected].sum())
    return torch.softmax(torch.stack(scores)/temperature, dim=0).cpu().tolist()
