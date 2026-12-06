"""Small reproducible local model/tokenizer fixtures, never pretrained biological models."""
from pathlib import Path


def create_smoke_base(out):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, set_seed

    out=Path(out)
    if out.exists():
        raise ValueError('smoke base output must be a new directory')
    set_seed(17)
    vocabulary={'[PAD]':0,'[UNK]':1,'[EOS]':2,**{chr(65+i):i+3 for i in range(26)}}
    raw=Tokenizer(WordLevel(vocabulary,unk_token='[UNK]'))
    raw.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]')
    tokenizer.chat_template="{% for message in messages %}{{ message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}Answer: {% endif %}"
    tokenizer.save_pretrained(out)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=64,hidden_size=64,intermediate_size=128,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=2048,
        pad_token_id=0,eos_token_id=2,bos_token_id=2,minimol_smoke_only=True))
    model.save_pretrained(out)
    return out
