#!/usr/bin/env python3
"""End-to-end versioned runner proof: warm-start, checkpoint resume, tensor equality."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from safetensors.torch import load_file

from minimol.decision_lora import canonical, generate_policy_benchmark, load_records

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',required=True)
p.add_argument('--base',help='Optional local toy base; otherwise a seeded fixture is created')
args=p.parse_args()
root=Path(args.out)
if root.exists():
    raise ValueError('new smoke output required')
root.mkdir(parents=True)
if not args.base:
    from minimol.training.decision_smoke import create_smoke_base
    args.base=str(create_smoke_base(root/'toy_base'))
generate_policy_benchmark(root/'all.jsonl',40)
data=root/'train_dev_cal.jsonl'
data.write_text(''.join(canonical(r.model_dump())+'\n' for r in load_records(root/'all.jsonl') if r.split!='test'))
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':'src','OMP_NUM_THREADS':'2'}
common=['train','--model',args.base,'--data',str(data),'--epochs','1','--rank','2','--accumulation','1',
        '--selection-groups','2','--eval-steps','2','--max-gpu-hours','1']
def run(name,extra):
    with (root/(name+'.log')).open('w') as log:
        subprocess.run([sys.executable,'scripts/tune_decision_lora_v2.py',*common,*extra],env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
origin=root/'origin'
run('origin',['--out',str(origin),'--max-steps','1'])
warmed=root/'warmed'
command=['--out',str(warmed),'--max-steps','4','--initial-adapter',str(origin/'adapter')]
run('continuous_warm',command)
checkpoint=warmed/'checkpoint-4/adapter_model.safetensors'
expected={k:v.clone() for k,v in load_file(str(checkpoint)).items()}
# Simulate a process lost after its regular step-2 checkpoint, keeping the same run signature.
(warmed/'status.json').write_text(json.dumps({'status':'failed','elapsed_seconds':.1,'error_type':'simulated_interruption'}))
run('resume_warm',command+['--resume',str(warmed/'checkpoint-2')])
actual=load_file(str(checkpoint))
result={'warm_start_resume_supported':True,'bit_exact_checkpoint4':all(expected[k].equal(actual[k]) for k in expected),
        'scope':'CPU runner-v2 checkpoint continuation after warm-start; no DDP/NF4 bit-exact claim'}
(root/'proof.json').write_text(json.dumps(result,indent=2)+'\n')
if not result['bit_exact_checkpoint4']:
    raise AssertionError('checkpoint continuation changed final adapter weights')
print(json.dumps(result,indent=2))
