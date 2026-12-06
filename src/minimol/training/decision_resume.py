"""Reproducible CPU proof of HF/PEFT optimizer and RNG checkpoint continuation."""
from __future__ import annotations

import json
from pathlib import Path


def prove_cpu_resume(out):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    from minimol.decision_lora import CompletionCollator

    out = Path(out)
    if out.exists():
        raise ValueError('resume proof output must be a new directory')
    out.mkdir(parents=True)
    # Variable tokens, shuffle and dropout make this sensitive to RNG/data-position mistakes.
    rows = [{'input_ids':[1,2,3,i%5+4,(i+1)%5+4,9], 'attention_mask':[1]*6,
             'labels':[-100]*4+[(i+1)%5+4,9]} for i in range(12)]

    def model():
        set_seed(17)
        base=LlamaForCausalLM(LlamaConfig(vocab_size=16,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
            attention_dropout=.1,pad_token_id=0,eos_token_id=9))
        return get_peft_model(base,LoraConfig(r=2,lora_alpha=4,lora_dropout=.1,
                              target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))

    class Interrupt(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step==2:
                control.should_training_stop=True
                control.should_save=True
            return control

    def trainer(module,directory,callbacks=()):
        args=TrainingArguments(output_dir=str(directory),max_steps=4,per_device_train_batch_size=2,
            gradient_accumulation_steps=2,learning_rate=.001,seed=17,data_seed=17,
            use_cpu=True,save_strategy='steps',save_steps=2,report_to=[],logging_strategy='no',
            disable_tqdm=True,dataloader_pin_memory=False)
        return Trainer(model=module,args=args,train_dataset=rows,
                       data_collator=CompletionCollator(0),callbacks=list(callbacks))

    initial=get_peft_model_state_dict(model())
    continuous=model()
    trainer(continuous,out/'continuous').train()
    interrupted=model()
    first=trainer(interrupted,out/'resumed',callbacks=[Interrupt()])
    first.train()
    assert first.state.global_step==2
    continued=model()
    trainer(continued,out/'resumed').train(resume_from_checkpoint=str(out/'resumed/checkpoint-2'))
    expected=get_peft_model_state_dict(continuous)
    actual=get_peft_model_state_dict(continued)
    max_diff=max(float((expected[key]-actual[key]).abs().max()) for key in expected)
    changed=any(not torch.equal(expected[key],initial[key]) for key in expected)
    result={'scope':'CPU single-process HF Trainer + PEFT LoRA; not DDP/NF4 bit-exact proof',
            'steps':4,'interrupted_at_step':2,'adapter_tensors':len(expected),
            'weights_changed':changed,'max_absolute_difference':max_diff,
            'bit_exact':all(torch.equal(expected[key],actual[key]) for key in expected)}
    (out/'resume_proof.json').write_text(json.dumps(result,indent=2)+'\n')
    if not changed or not result['bit_exact']:
        raise AssertionError('CPU adapter continuation did not reproduce continuous training')
    return result
